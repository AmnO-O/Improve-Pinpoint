"""Stage 2: Multimodal rerankers (pointwise Qwen3/InternVL3 and listwise LightOn-rerank-LW)."""
import json
import re
from PIL import Image
import torch
from torch import nn


DEFAULT_SYSTEM_PROMPT = (
    "Judge whether the Document meets the requirements based on the Query and the Instruct provided. "
    "Note that the answer can only be 'yes' or 'no'."
)
DEFAULT_INSTRUCT = (
    "Given reference image(s) and a modification instruction, judge if the candidate image is the target."
)


class Qwen3VLReranker(nn.Module):
    """Scores (query_refs + instruction, candidate_image) pairs via sigmoid(logit('yes') - logit('no'))."""

    def __init__(
        self,
        model,
        processor,
        yes_token_id: int,
        no_token_id: int,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        instruct: str = DEFAULT_INSTRUCT,
        label_multi_images: bool = False,
    ):
        super().__init__()
        self.model = model
        self.processor = processor
        self.yes_token_id = int(yes_token_id)
        self.no_token_id = int(no_token_id)
        self.system_prompt = system_prompt
        self.instruct = instruct
        self.label_multi_images = label_multi_images

    @classmethod
    def from_pretrained(
        cls,
        model_name: str = "Qwen/Qwen3-VL-Reranker-2B",
        device: str = "cuda",
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        instruct: str = DEFAULT_INSTRUCT,
        max_pixels: int = 448 * 448,
        lora_path: str | None = None,
        label_multi_images: bool = False,
        prune_vocab: int | None = None,
        load_in_4bit: bool = False,
    ):
        from transformers import AutoModelForImageTextToText, AutoProcessor

        target_device = torch.device(device)
        if load_in_4bit and (lora_path or prune_vocab or target_device.type != "cuda"):
            raise ValueError("load_in_4bit requires CUDA and cannot be combined with lora_path or prune_vocab")
        dtype = torch.float16 if target_device.type == "cuda" else torch.float32
        try:
            processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True, max_pixels=max_pixels)
        except TypeError:
            processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
        tokenizer = getattr(processor, "tokenizer", processor)
        tokenizer.padding_side = "left"

        if load_in_4bit:
            from transformers import BitsAndBytesConfig
            qcfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )
            model = AutoModelForImageTextToText.from_pretrained(
                model_name, quantization_config=qcfg, device_map={"": str(target_device)}, trust_remote_code=True
            )
        else:
            model = AutoModelForImageTextToText.from_pretrained(
                model_name, torch_dtype=dtype, trust_remote_code=True
            ).to(target_device)
        if lora_path:
            from ml.pipeline import guard_peft_torchao
            guard_peft_torchao()
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, lora_path).merge_and_unload()
        if prune_vocab:
            prune_qwen_reranker_vocab(model, processor, keep_bpe_tokens=prune_vocab)

        yes_ids = tokenizer.encode("yes", add_special_tokens=False)
        no_ids = tokenizer.encode("no", add_special_tokens=False)
        if not yes_ids or not no_ids:
            raise ValueError("Could not resolve 'yes'/'no' token IDs from tokenizer")

        model.eval()
        return cls(model, processor, yes_ids[-1], no_ids[-1], system_prompt=system_prompt, instruct=instruct, label_multi_images=label_multi_images)

    @property
    def device(self):
        return next(self.model.parameters()).device

    def build_pair_conversation(self, instruction_text: str, num_refs: int):
        user_content = [{"type": "text", "text": f"<Instruct>: {self.instruct}\n<Query>: "}]
        for idx in range(1, num_refs + 1):
            if self.label_multi_images and num_refs > 1:
                user_content.append({"type": "text", "text": f"<img{idx}>: "})
            user_content.append({"type": "image"})
        user_content.append({"type": "text", "text": f"{instruction_text}\n<Document>: "})
        user_content.append({"type": "image"})
        return [
            {"role": "system", "content": [{"type": "text", "text": self.system_prompt}]},
            {"role": "user", "content": user_content},
        ]

    @torch.inference_mode()
    def score_candidates(
        self,
        ref_paths,
        instruction_text: str,
        candidate_paths,
        batch_size: int = 4,
        return_logits: bool = False,
    ) -> list[float]:
        """Return relevance probabilities in (0, 1) (or raw yes-no logits) for each candidate image path."""
        self.eval()
        ref_imgs = []
        for p in ref_paths:
            with Image.open(p) as im:
                ref_imgs.append(im.convert("RGB"))

        scores = []
        conv = self.build_pair_conversation(instruction_text, len(ref_imgs))
        prompt_text = self.processor.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)

        for start in range(0, len(candidate_paths), batch_size):
            chunk_paths = candidate_paths[start:start + batch_size]
            texts = [prompt_text] * len(chunk_paths)
            flat_images = []
            for cand_path in chunk_paths:
                flat_images.extend(ref_imgs)
                with Image.open(cand_path) as im:
                    flat_images.append(im.convert("RGB"))

            raw = self.processor(
                text=texts,
                images=flat_images,
                padding=True,
                return_tensors="pt",
            )
            inputs = {k: v.to(self.device) if hasattr(v, "to") else v for k, v in raw.items()}
            try:
                # Only compute lm_head logits on the final token (avoids ~3GB vocab allocation).
                outputs = self.model(**inputs, logits_to_keep=1, return_dict=True)
            except TypeError:
                outputs = self.model(**inputs, return_dict=True)
            # With left-padding, the final position [-1] is the next-token prediction logit.
            last_logits = outputs.logits[:, -1, :].float()
            diff = last_logits[:, self.yes_token_id] - last_logits[:, self.no_token_id]
            vals = diff if return_logits else torch.sigmoid(diff)
            scores.extend(vals.cpu().tolist())

        return scores


def parse_listwise_ranking(text: str, num_candidates: int) -> list[int]:
    """Parse permutation like '[2] > [4] > [1] > [3]' into 0-based indices, preserving fallback order."""
    raw = re.findall(r"\[(\d+)\]", text) or re.findall(r"\b(\d+)\b", text)
    seen = set()
    order = []
    for tok in raw:
        idx = int(tok) - 1
        if 0 <= idx < num_candidates and idx not in seen:
            seen.add(idx)
            order.append(idx)
    for idx in range(num_candidates):
        if idx not in seen:
            order.append(idx)
    return order


class LightOnListwiseReranker(nn.Module):
    """Sliding-window generative listwise reranker for lightonai/LightOn-rerank-LW-*."""

    def __init__(self, model, processor, window_size: int = 4, stride: int = 2, max_new_tokens: int = 64):
        super().__init__()
        self.model = model
        self.processor = processor
        self.window_size = window_size
        self.stride = stride
        self.max_new_tokens = max_new_tokens

    @classmethod
    def from_pretrained(
        cls,
        model_name: str = "lightonai/LightOn-rerank-LW-0.8B",
        device: str = "cuda",
        window_size: int = 4,
        stride: int = 2,
        max_pixels: int = 448 * 448,
        lora_path: str | None = None,
        label_multi_images: bool = False,
    ):
        from transformers import AutoModelForImageTextToText, AutoProcessor

        target_device = torch.device(device)
        dtype = torch.float16 if target_device.type == "cuda" else torch.float32
        try:
            processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True, max_pixels=max_pixels)
        except TypeError:
            processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
        model = AutoModelForImageTextToText.from_pretrained(
            model_name, torch_dtype=dtype, trust_remote_code=True
        ).to(target_device)
        if lora_path:
            from ml.pipeline import guard_peft_torchao
            guard_peft_torchao()
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, lora_path).merge_and_unload()
        model.eval()
        return cls(model, processor, window_size=window_size, stride=stride)

    @property
    def device(self):
        return next(self.model.parameters()).device

    def build_window_conversation(self, instruction_text: str, num_refs: int, num_cands: int):
        user_content = [{"type": "text", "text": "Query reference image(s) and modification instruction:\n"}]
        for _ in range(num_refs):
            user_content.append({"type": "image"})
        user_content.append({"type": "text", "text": f"\nInstruction: {instruction_text}\n\nCandidates:\n"})
        for i in range(1, num_cands + 1):
            user_content.append({"type": "text", "text": f"[{i}] "})
            user_content.append({"type": "image"})
        labels = " > ".join(f"[{i}]" for i in range(1, num_cands + 1))
        user_content.append({
            "type": "text",
            "text": f"\nRank all {num_cands} candidates from most relevant to least relevant in the format {labels}.",
        })
        return [{"role": "user", "content": user_content}]

    @torch.inference_mode()
    def _rank_window(self, ref_imgs: list, instruction_text: str, cand_imgs: list) -> list[int]:
        conv = self.build_window_conversation(instruction_text, len(ref_imgs), len(cand_imgs))
        prompt_text = self.processor.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
        raw = self.processor(
            text=[prompt_text],
            images=ref_imgs + cand_imgs,
            padding=True,
            return_tensors="pt",
        )
        inputs = {k: v.to(self.device) if hasattr(v, "to") else v for k, v in raw.items()}
        out_ids = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        gen_ids = out_ids[0, inputs["input_ids"].shape[1]:]
        tokenizer = getattr(self.processor, "tokenizer", self.processor)
        text = tokenizer.decode(gen_ids, skip_special_tokens=True)
        return parse_listwise_ranking(text, len(cand_imgs))

    @torch.inference_mode()
    def score_candidates(
        self,
        ref_paths,
        instruction_text: str,
        candidate_paths,
        batch_size: int = 1,
        return_logits: bool = False,
    ) -> list[float]:
        """Run bottom-to-top sliding-window listwise reranking and return scores in (0, 1) (or logits)."""
        self.eval()
        n = len(candidate_paths)
        if n <= 1:
            return [0.0 if return_logits else 0.5] * n

        ref_imgs = []
        for p in ref_paths:
            with Image.open(p) as im:
                ref_imgs.append(im.convert("RGB"))
        cand_imgs = []
        for p in candidate_paths:
            with Image.open(p) as im:
                cand_imgs.append(im.convert("RGB"))

        order = list(range(n))
        end = n
        while True:
            start = max(0, end - self.window_size)
            window = order[start:end]
            if len(window) >= 2:
                perm = self._rank_window(ref_imgs, instruction_text, [cand_imgs[i] for i in window])
                order[start:end] = [window[p] for p in perm]
            if start == 0:
                break
            end -= self.stride

        scores = [0.0] * n
        for rank, orig_idx in enumerate(order):
            p = 1.0 - (rank + 1) / (n + 1)
            scores[orig_idx] = float(torch.logit(torch.tensor(p))) if return_logits else p
        return scores


def prune_qwen_reranker_vocab(model, processor, keep_bpe_tokens: int = 20000):
    """Prune BPE vocab to first keep_bpe_tokens + special/added tokens + 'yes'/'no', remapping embeddings & config IDs."""
    from tokenizers import Tokenizer

    tokenizer = getattr(processor, "tokenizer", processor)
    backend = getattr(tokenizer, "_tokenizer", getattr(tokenizer, "backend_tokenizer", None))
    if backend is None:
        raise ValueError("Tokenizer does not expose a fast tokenizers backend for vocab pruning")

    tok_json = json.loads(backend.to_str())
    old_vocab: dict[str, int] = tok_json["model"]["vocab"]
    added_tokens: list[dict] = tok_json.get("added_tokens", [])
    added_ids = {int(entry["id"]) for entry in added_tokens}

    must_keep_ids = set(added_ids)
    for word in ("yes", "no"):
        must_keep_ids.update(tokenizer.encode(word, add_special_tokens=False))

    kept_ids = sorted(
        {oid for oid in old_vocab.values() if oid < keep_bpe_tokens} | must_keep_ids
    )
    old_to_new = {oid: nid for nid, oid in enumerate(kept_ids)}
    kept_tokens = {tok for tok, oid in old_vocab.items() if oid in old_to_new}
    for entry in added_tokens:
        kept_tokens.add(entry["content"])

    tok_json["model"]["vocab"] = {tok: old_to_new[oid] for tok, oid in old_vocab.items() if oid in old_to_new}
    if tok_json["model"].get("merges"):
        new_merges = []
        for m in tok_json["model"]["merges"]:
            a, b = m if isinstance(m, (list, tuple)) else m.split(" ", 1)
            if a in kept_tokens and b in kept_tokens and (a + b) in kept_tokens:
                new_merges.append(m)
        tok_json["model"]["merges"] = new_merges
    for entry in added_tokens:
        entry["id"] = old_to_new[int(entry["id"])]

    new_backend = Tokenizer.from_str(json.dumps(tok_json))
    if hasattr(tokenizer, "_tokenizer"):
        tokenizer._tokenizer = new_backend

    # Slice input embeddings & output lm_head (tie only if weights actually share storage)
    old_embed = model.get_input_embeddings()
    old_head = model.get_output_embeddings()
    keep_idx = torch.tensor(kept_ids, dtype=torch.long, device=old_embed.weight.device)
    new_vocab_size = len(kept_ids)
    weights_tied = (
        old_head is not None
        and (
            old_head.weight is old_embed.weight
            or (
                old_head.weight.data_ptr() == old_embed.weight.data_ptr()
                and old_head.weight.shape == old_embed.weight.shape
            )
        )
    )
    new_embed = nn.Embedding(
        new_vocab_size, old_embed.embedding_dim, dtype=old_embed.weight.dtype, device=old_embed.weight.device
    )
    with torch.no_grad():
        new_embed.weight.copy_(old_embed.weight[keep_idx])
    model.set_input_embeddings(new_embed)

    if old_head is not None:
        new_head = nn.Linear(
            old_head.in_features, new_vocab_size, bias=(old_head.bias is not None),
            dtype=old_head.weight.dtype, device=old_head.weight.device,
        )
        if weights_tied:
            new_head.weight = new_embed.weight
        else:
            with torch.no_grad():
                new_head.weight.copy_(old_head.weight[keep_idx])
        if old_head.bias is not None:
            with torch.no_grad():
                new_head.bias.copy_(old_head.bias[keep_idx])
        model.set_output_embeddings(new_head)

    # Remap special token IDs and vocab_size across model configs
    cfgs = [model.config]
    for sub_name in ("text_config", "language_config", "llm_config"):
        sub = getattr(model.config, sub_name, None)
        if sub is not None:
            cfgs.append(sub)
    if hasattr(model, "generation_config") and model.generation_config is not None:
        cfgs.append(model.generation_config)
    for cfg in cfgs + [processor, tokenizer]:
        if hasattr(cfg, "vocab_size"):
            try:
                cfg.vocab_size = new_vocab_size
            except AttributeError:
                pass
        for attr in ("bos_token_id", "eos_token_id", "pad_token_id", "image_token_id", "video_token_id", "vision_start_token_id", "vision_end_token_id"):
            val = getattr(cfg, attr, None)
            if isinstance(val, int) and val in old_to_new:
                setattr(cfg, attr, old_to_new[val])
            elif isinstance(val, list):
                setattr(cfg, attr, [old_to_new[v] for v in val if v in old_to_new])
    return new_vocab_size


prune_vocab_for_4b = prune_qwen_reranker_vocab


def load_stage2_reranker(
    model_name: str,
    device: str = "cuda",
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    instruct: str = DEFAULT_INSTRUCT,
    reranker_lora: str | None = None,
    label_multi_images: bool = False,
    prune_vocab: int | None = None,
    max_pixels: int = 448 * 448,
    load_in_4bit: bool = False,
):
    """Dispatch pointwise (Qwen3/InternVL3) vs listwise (LightOn-rerank-LW) Stage 2 reranker."""
    lower = model_name.lower()
    if "lighton" in lower and "-lw-" in lower:
        return LightOnListwiseReranker.from_pretrained(model_name, device=device, lora_path=reranker_lora)
    return Qwen3VLReranker.from_pretrained(
        model_name, device=device, system_prompt=system_prompt, instruct=instruct,
        max_pixels=max_pixels, lora_path=reranker_lora, label_multi_images=label_multi_images,
        prune_vocab=prune_vocab, load_in_4bit=load_in_4bit,
    )
