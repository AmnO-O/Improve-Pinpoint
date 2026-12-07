"""Stage 2: Qwen3-VL-Reranker-2B pointwise multimodal reranker using yes/no logit scoring."""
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
    ):
        super().__init__()
        self.model = model
        self.processor = processor
        self.yes_token_id = int(yes_token_id)
        self.no_token_id = int(no_token_id)
        self.system_prompt = system_prompt
        self.instruct = instruct

    @classmethod
    def from_pretrained(
        cls,
        model_name: str = "Qwen/Qwen3-VL-Reranker-2B",
        device: str = "cuda",
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        instruct: str = DEFAULT_INSTRUCT,
        max_pixels: int = 448 * 448,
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
        model.eval()
        return cls(model, processor, yes_ids[-1], no_ids[-1], system_prompt=system_prompt, instruct=instruct)

    @property
    def device(self):
        return next(self.model.parameters()).device

    def build_pair_conversation(self, instruction_text: str, num_refs: int):
        user_content = [{"type": "text", "text": f"<Instruct>: {self.instruct}\n<Query>: "}]
        for _ in range(num_refs):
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
