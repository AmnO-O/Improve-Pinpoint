"""Stage 2: Multimodal rerankers (pointwise Qwen3/InternVL3 and listwise LightOn-rerank-LW)."""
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
    ):
        from transformers import AutoModelForImageTextToText, AutoProcessor

        target_device = torch.device(device)
        dtype = torch.float16 if target_device.type == "cuda" else torch.float32
        try:
            processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True, max_pixels=max_pixels)
        except TypeError:
            processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
        tokenizer = getattr(processor, "tokenizer", processor)
        tokenizer.padding_side = "left"

        yes_ids = tokenizer.encode("yes", add_special_tokens=False)
        no_ids = tokenizer.encode("no", add_special_tokens=False)
        if not yes_ids or not no_ids:
            raise ValueError("Could not resolve 'yes'/'no' token IDs from tokenizer")

        model = AutoModelForImageTextToText.from_pretrained(
            model_name, torch_dtype=dtype, trust_remote_code=True
        ).to(target_device)
        if lora_path:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, lora_path).merge_and_unload()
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
    def score_candidates(self, ref_paths, instruction_text: str, candidate_paths, batch_size: int = 4) -> list[float]:
        """Return relevance probabilities in (0, 1) for each candidate image path."""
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
            probs = torch.sigmoid(diff)
            scores.extend(probs.cpu().tolist())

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
    def score_candidates(self, ref_paths, instruction_text: str, candidate_paths, batch_size: int = 1) -> list[float]:
        """Run bottom-to-top sliding-window listwise reranking and return scores in (0, 1)."""
        self.eval()
        n = len(candidate_paths)
        if n <= 1:
            return [0.5] * n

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
            scores[orig_idx] = 1.0 - (rank + 1) / (n + 1)
        return scores


def load_stage2_reranker(
    model_name: str,
    device: str = "cuda",
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    instruct: str = DEFAULT_INSTRUCT,
    reranker_lora: str | None = None,
    label_multi_images: bool = False,
):
    """Dispatch pointwise (Qwen3/InternVL3) vs listwise (LightOn-rerank-LW) Stage 2 reranker."""
    lower = model_name.lower()
    if "lighton" in lower and "-lw-" in lower:
        return LightOnListwiseReranker.from_pretrained(model_name, device=device, lora_path=reranker_lora)
    return Qwen3VLReranker.from_pretrained(
        model_name, device=device, system_prompt=system_prompt, instruct=instruct,
        lora_path=reranker_lora, label_multi_images=label_multi_images,
    )
