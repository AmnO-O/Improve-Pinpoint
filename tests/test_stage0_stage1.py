"""Unit tests for Stage 0 (PoolerCache) and Stage 1 (BGERetriever, VectorSearch, train_stage1)."""
from types import SimpleNamespace
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from ml.config import TrainStage1Config
from ml.indexer import EmbeddingCache, PoolerCache, build_pooler_cache, merge_embedding_shards, merge_pooler_shards, save_embedding_cache
from ml.pipeline import fuse_and_rerank, retrieve_top_c
from ml.reranker import Qwen3VLReranker
from ml.retriever import BGERetriever, MultiImageFusion, Qwen3VLRetriever, VectorSearch, last_token_pool
from training.benchmark_stage1_pinpoint import signature_to_url
from training.datasets import Query, RetrievalData
from training.datasets.cirr_public import load_cirr_public
from training.encode_parallel import shard_dict
from training.evaluate import evaluate_predictions
from training.predict_cirr_public import write_submission_zip
from training.train_stage1 import train_stage1
from training.train_stage1_qwen3 import fp32_infonce_loss, grad_cache_step


class _MockVisionModel(nn.Module):
    def __init__(self, hidden=16):
        super().__init__()
        self.proj = nn.Linear(3, hidden)

    def forward(self, pixel_values, return_dict=True):
        pooled = self.proj(pixel_values.mean(dim=(-2, -1)))
        return SimpleNamespace(pooler_output=pooled)


class _MockBackbone(nn.Module):
    def __init__(self, vision_dim=16, proj_dim=8):
        super().__init__()
        self.config = SimpleNamespace(
            projection_dim=proj_dim,
            text_config=SimpleNamespace(max_position_embeddings=32),
        )
        self.vision_model = _MockVisionModel(vision_dim)
        self.visual_projection = nn.Linear(vision_dim, proj_dim, bias=False)
        self.text_embed = nn.Embedding(64, proj_dim)
        self.text_projection = nn.Linear(proj_dim, proj_dim, bias=False)

    def get_image_features(self, pixel_values):
        return self.visual_projection(self.vision_model(pixel_values=pixel_values).pooler_output)

    def get_text_features(self, input_ids, **kwargs):
        return self.text_projection(self.text_embed(input_ids).mean(dim=1))


class _MockProcessor:
    def __call__(self, images=None, text=None, padding=True, return_tensors="pt"):
        if images is not None:
            tensors = []
            for img in images:
                r, g, b = img.getpixel((0, 0))
                t = torch.zeros(3, 8, 8)
                t[0], t[1], t[2] = r / 255.0, g / 255.0, b / 255.0
                tensors.append(t)
            return {"pixel_values": torch.stack(tensors)}
        max_len = max(len(t.split()) for t in text)
        ids = torch.zeros(len(text), max_len, dtype=torch.long)
        for r, t in enumerate(text):
            for c, w in enumerate(t.split()):
                ids[r, c] = (sum(ord(ch) for ch in w) % 63) + 1
        return {"input_ids": ids}


def _make_dataset(tmp_path):
    gallery = {}
    for name in ("g0", "g1", "g2", "g3", "g4"):
        p = tmp_path / f"{name}.png"
        Image.new("RGB", (8, 8), color=(30 * int(name[1]), 50, 80)).save(p)
        gallery[name] = p
    queries = [
        Query("q1", ("g0",), "make it blue", positive_ids=("g2",), subset_ids=("g0", "g1", "g2", "g3")),
        Query("q2", ("g0", "g1"), "combine both", positive_ids=("g4",), subset_ids=("g0", "g1", "g3", "g4")),
    ]
    return RetrievalData(queries, gallery, split="train", protocol="cirr")


def test_multi_image_fusion_mean_and_attention():
    img = torch.tensor([[[1.0, 0.0], [0.0, 1.0]], [[2.0, 2.0], [9.0, 9.0]]])
    mask = torch.tensor([[True, True], [True, False]])
    txt = torch.tensor([[1.0, 0.0], [0.0, 1.0]])

    mean_fusion = MultiImageFusion(dim=2, mode="mean", max_images=2)
    out_mean = mean_fusion(img, txt, mask)
    assert torch.allclose(out_mean[0], torch.tensor([0.5, 0.5]))
    assert torch.allclose(out_mean[1], torch.tensor([2.0, 2.0]))

    attn_fusion = MultiImageFusion(dim=2, mode="attention", max_images=2)
    out_attn = attn_fusion(img, txt, mask)
    assert out_attn.shape == (2, 2)
    assert torch.isfinite(out_attn).all()


def test_pooler_cache_matches_direct_encode_and_vector_search(tmp_path):
    data = _make_dataset(tmp_path)
    model = BGERetriever(_MockBackbone(), _MockProcessor(), fusion="mean")

    meta = build_pooler_cache(model, data.gallery, tmp_path / "cache", batch_size=2, dtype="float32")
    assert meta["count"] == 5
    cache = PoolerCache(tmp_path / "cache")

    projected = cache.project_gallery(model.backbone.visual_projection, device="cpu")
    direct = model.encode_gallery(model.pixels([data.gallery[i] for i in cache.ids]))
    assert torch.allclose(projected, direct, atol=1e-5)

    out = retrieve_top_c(model, data, cache, VectorSearch, k=3, batch_size=2, mode="composed")
    assert len(out["predictions"]["q1"]) == 3
    assert "g0" not in out["predictions"]["q1"]
    assert "g0" not in out["predictions"]["q2"] and "g1" not in out["predictions"]["q2"]

    metrics = evaluate_predictions(out["predictions"], data.queries, ks=(1, 3), subset_predictions=out["subsets"])
    assert 0.0 <= metrics["Recall@1"] <= 1.0
    assert "SubsetRecall@1" in metrics


def test_train_stage1_updates_projection_and_blocks_pinpoint(tmp_path):
    data = _make_dataset(tmp_path)
    model = BGERetriever(_MockBackbone(), _MockProcessor(), fusion="mean")
    cfg = TrainStage1Config(
        device="cpu",
        steps=3,
        batch_size=2,
        hard_negatives=2,
        amp=False,
        save_every=2,
        output=str(tmp_path / "ckpt.pt"),
    )
    history = train_stage1(model, data, cfg)
    assert len(history) == 3
    assert (tmp_path / "ckpt.pt").is_file()
    assert (tmp_path / "ckpt.log.json").is_file()

    # PinPoint must never be used for training.
    pp_data = RetrievalData(data.queries, data.gallery, split="test", protocol="pinpoint")
    try:
        train_stage1(model, pp_data, cfg)
        assert False, "Expected ValueError for PinPoint training"
    except ValueError:
        pass


def test_last_token_pool_left_and_right_padding():
    hidden = torch.tensor([
        [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
        [[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]],
    ])
    left_mask = torch.tensor([[0, 1, 1], [1, 1, 1]])
    assert torch.allclose(last_token_pool(hidden, left_mask), torch.tensor([[5.0, 6.0], [11.0, 12.0]]))

    right_mask = torch.tensor([[1, 1, 0], [1, 0, 0]])
    assert torch.allclose(last_token_pool(hidden, right_mask), torch.tensor([[3.0, 4.0], [7.0, 8.0]]))
    assert signature_to_url("afd9ded10f1efd368cd8294da0bb34ce").endswith("/af/d9/de/afd9ded10f1efd368cd8294da0bb34ce.jpg")


def test_shard_and_merge_pooler_cache_matches_single_gpu(tmp_path):
    data = _make_dataset(tmp_path)
    model = BGERetriever(_MockBackbone(), _MockProcessor(), fusion="mean")

    build_pooler_cache(model, data.gallery, tmp_path / "single", batch_size=2, dtype="float32")
    s0 = shard_dict(data.gallery, rank=0, world_size=2)
    s1 = shard_dict(data.gallery, rank=1, world_size=2)
    assert set(s0) | set(s1) == set(data.gallery) and not (set(s0) & set(s1))

    build_pooler_cache(model, s0, tmp_path / "shard0", batch_size=2, dtype="float32")
    build_pooler_cache(model, s1, tmp_path / "shard1", batch_size=2, dtype="float32")
    meta = merge_pooler_shards([tmp_path / "shard0", tmp_path / "shard1"], tmp_path / "merged")
    assert meta["count"] == 5

    single = PoolerCache(tmp_path / "single")
    merged = PoolerCache(tmp_path / "merged")
    assert single.ids == merged.ids
    assert torch.allclose(single.pooler, merged.pooler, atol=1e-5)


class _MockQwen3Model(nn.Module):
    def __init__(self, hidden=16):
        super().__init__()
        self.proj = nn.Linear(1, hidden)

    def forward(self, input_ids, attention_mask, **kwargs):
        seq = input_ids.float().unsqueeze(-1)
        return SimpleNamespace(last_hidden_state=self.proj(seq))


class _MockQwen3Processor:
    def __init__(self):
        self.calls = []

    def apply_chat_template(self, conv, tokenize=False, add_generation_prompt=False):
        self.calls.append((conv, add_generation_prompt))
        roles = "|".join(m["role"] for m in conv)
        return f"{roles}|gen={add_generation_prompt}"

    def __call__(self, text, images=None, padding=True, return_tensors="pt"):
        ids = torch.tensor([[1, 2, 3, 4] for _ in text], dtype=torch.long)
        mask = torch.ones_like(ids)
        return {"input_ids": ids, "attention_mask": mask}


def test_qwen3_retriever_official_prompt_mrl_and_embedding_cache(tmp_path):
    data = _make_dataset(tmp_path)
    proc = _MockQwen3Processor()
    retriever = Qwen3VLRetriever(_MockQwen3Model(hidden=16), proc, embed_dim=8)

    g_ids = sorted(data.gallery.keys())
    g_emb = retriever.encode_gallery_paths([data.gallery[i] for i in g_ids], batch_size=2)
    assert g_emb.shape == (5, 8)
    assert torch.allclose(g_emb.norm(dim=-1), torch.ones(5), atol=1e-5)
    assert all(conv[0]["role"] == "user" and add_gen is False for conv, add_gen in proc.calls)

    q_emb = retriever.encode_queries(data.queries, data.gallery, batch_size=2, mode="composed")
    assert q_emb.shape == (2, 8)
    assert torch.allclose(q_emb.norm(dim=-1), torch.ones(2), atol=1e-5)

    save_embedding_cache(g_ids[:3], g_emb[:3], tmp_path / "e0", dtype="float32")
    save_embedding_cache(g_ids[3:], g_emb[3:], tmp_path / "e1", dtype="float32")
    meta = merge_embedding_shards([tmp_path / "e0", tmp_path / "e1"], tmp_path / "e_merged")
    assert meta["count"] == 5 and meta["dim"] == 8
    loaded = EmbeddingCache(tmp_path / "e_merged")
    assert loaded.ids == g_ids
    assert torch.allclose(loaded.embeddings, g_emb, atol=1e-5)


def test_fp32_infonce_and_grad_cache_equivalence():
    torch.manual_seed(0)
    q_x = torch.randn(4, 6)
    t_x = torch.randn(6, 6)
    pos = torch.zeros(4, 6, dtype=torch.bool)
    for i in range(4):
        pos[i, i] = True

    # fp16 input must stay finite in fp32_infonce_loss even at low temperature
    loss16 = fp32_infonce_loss(q_x.half(), t_x.half(), pos, temperature=0.05)
    assert loss16.dtype == torch.float32 and torch.isfinite(loss16)

    # GradCache must match full-batch backward gradients
    lin_ref = nn.Linear(6, 8)
    lin_gc = nn.Linear(6, 8)
    lin_gc.load_state_dict(lin_ref.state_dict())

    loss_ref = fp32_infonce_loss(lin_ref(q_x), lin_ref(t_x), pos, temperature=0.07)
    loss_ref.backward()

    loss_gc = grad_cache_step(
        lambda xs: lin_gc(torch.stack(xs)),
        lambda xs: lin_gc(torch.stack(xs)),
        list(q_x),
        list(t_x),
        pos,
        temperature=0.07,
        micro_batch=2,
    )
    assert abs(loss_gc - float(loss_ref.detach())) < 1e-5
    assert torch.allclose(lin_ref.weight.grad, lin_gc.weight.grad, atol=1e-5)


class _MockRerankerModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(self, input_ids, **kwargs):
        b = input_ids.shape[0]
        logits = torch.zeros(b, input_ids.shape[1], 10)
        # Candidate 0 gets higher logit at yes=3 than no=4; candidate 1 gets opposite.
        logits[0, -1, 3], logits[0, -1, 4] = 3.0, 0.0
        if b > 1:
            logits[1, -1, 3], logits[1, -1, 4] = 0.0, 3.0
        return SimpleNamespace(logits=logits)


def test_qwen3_reranker_and_score_fusion(tmp_path):
    data = _make_dataset(tmp_path)
    proc = _MockQwen3Processor()
    reranker = Qwen3VLReranker(_MockRerankerModel(), proc, yes_token_id=3, no_token_id=4)
    probs = reranker.score_candidates([data.gallery["g0"]], "make it blue", [data.gallery["g2"], data.gallery["g1"]], batch_size=2)
    assert len(probs) == 2 and probs[0] > 0.9 and probs[1] < 0.1

    # Stage 1 ranked g1 > g2, but reranker strongly prefers g2 -> alpha=0 flips to [g2, g1, g3]
    fused = fuse_and_rerank(["g1", "g2"], [0.9, 0.8], [probs[1], probs[0]], alpha=0.0, tail_ids=["g3"])
    assert fused == ["g2", "g1", "g3"]
    # alpha=1.0 preserves Stage 1 order
    s1_only = fuse_and_rerank(["g1", "g2"], [0.9, 0.8], [probs[1], probs[0]], alpha=1.0, tail_ids=["g3"])
    assert s1_only == ["g1", "g2", "g3"]
    # 5-feature weights favoring Stage 1 + RRF override weak Stage 2 preference
    fw = fuse_and_rerank(["g1", "g2"], [0.9, 0.8], [probs[1], probs[0]], tail_ids=["g3"], fusion_weights=[1.0, 0.0, 2.0, 1.0, 0.0])
    assert fw == ["g1", "g2", "g3"]


def test_cirr_public_loader_and_submission_zip(tmp_path):
    import csv, io, json, zipfile

    img_dir = tmp_path / "imgs" / "dev"
    img_dir.mkdir(parents=True)
    Image.new("RGB", (8, 8), color=(10, 20, 30)).save(img_dir / "a.png")
    Image.new("RGB", (8, 8), color=(40, 50, 60)).save(img_dir / "b.png")

    inner_buf = io.BytesIO()
    with zipfile.ZipFile(inner_buf, "w") as izf:
        izf.writestr("queries.csv", "input_id,instruction,reference_image_id,reference_image_id_2\ncirr:val:q:1,make red,cirr:img:a,\ncirr:val:q:2,empty,cirr:img:b,\n")
        izf.writestr("images.csv", "image_id,location\ncirr:img:a,dev/a.png\ncirr:img:b,dev/b.png\n")
    outer_zip = tmp_path / "cirr-public-data.zip"
    with zipfile.ZipFile(outer_zip, "w") as ozf:
        ozf.writestr("public-inputs.zip", inner_buf.getvalue())

    data = load_cirr_public(outer_zip, tmp_path / "imgs")
    assert len(data.queries) == 2 and data.queries[0].query_id == "cirr:val:q:1"
    assert data.gallery["cirr:img:a"].is_file()

    csv_path = tmp_path / "submission.csv"
    zip_path = tmp_path / "submission.zip"
    write_submission_zip({"cirr:val:q:1": ["cirr:img:b"], "cirr:val:q:2": []}, data.queries, csv_path, zip_path)

    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    assert rows[0] == ["input_id", "image_ids"]
    assert rows[1] == ["cirr:val:q:1", json.dumps(["cirr:img:b"])]
    assert rows[2] == ["cirr:val:q:2", "[]"]
    with zipfile.ZipFile(zip_path) as zf:
        assert zf.namelist() == ["submission.csv"]


def test_lighton_listwise_reranker_and_sliding_window(tmp_path):
    from unittest.mock import patch
    from PIL import Image
    import torch
    from ml.pipeline import fuse_and_rerank
    from ml.reranker import LightOnListwiseReranker, load_stage2_reranker, parse_listwise_ranking

    assert parse_listwise_ranking("[2] > [4] > [1] > [3]", 4) == [1, 3, 0, 2]
    assert parse_listwise_ranking("best is [3] then [1]", 4) == [2, 0, 1, 3]

    class _FakeTok:
        def decode(self, ids, skip_special_tokens=True):
            n = int(ids[0].item())
            return " > ".join(f"[{i}]" for i in range(n, 0, -1))

    class _FakeProc:
        tokenizer = _FakeTok()

        def apply_chat_template(self, conv, tokenize=False, add_generation_prompt=True):
            return f"prompt:{len(conv[0]['content'])}"

        def __call__(self, text, images, padding=True, return_tensors="pt"):
            # Encode candidate count = len(images) - 1 (1 ref image) into generated token
            return {"input_ids": torch.tensor([[10, 11]]), "num_cands": len(images) - 1}

    class _FakeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1))

        def generate(self, input_ids, num_cands=4, **kwargs):
            return torch.tensor([[10, 11, num_cands]])

    ref = tmp_path / "ref.png"
    Image.new("RGB", (8, 8), (10, 20, 30)).save(ref)
    cands = []
    for i in range(6):
        p = tmp_path / f"c{i}.png"
        Image.new("RGB", (8, 8), (i * 20, 0, 0)).save(p)
        cands.append(p)

    reranker = LightOnListwiseReranker(_FakeModel(), _FakeProc(), window_size=4, stride=2)
    scores = reranker.score_candidates([ref], "change color", cands)
    assert len(scores) == 6
    assert all(0.0 < s < 1.0 for s in scores)
    assert len(set(scores)) == 6
    # Window [2:6] reverses [2,3,4,5]->[5,4,3,2], then [0:4] reverses [0,1,5,4]->[4,5,1,0]
    assert max(range(6), key=lambda i: scores[i]) == 4

    fused = fuse_and_rerank([f"c{i}" for i in range(6)], [1.0 - 0.1 * i for i in range(6)], scores, alpha=0.0)
    assert fused[0] == "c4"

    with patch.object(LightOnListwiseReranker, "from_pretrained", return_value="ok") as m:
        assert load_stage2_reranker("lightonai/LightOn-rerank-LW-0.8B", device="cpu") == "ok"
        m.assert_called_once()


def test_lighton_listwise_sft_sample_and_label_masking(tmp_path):
    import random
    import torch
    from PIL import Image
    from training.datasets import Query
    from training.train_stage2_lighton import build_cirr_listwise_sample, build_listwise_sft_example

    q = Query(
        query_id="q1",
        reference_ids=("ref0",),
        instruction="make it blue",
        positive_ids=("pos1",),
        subset_ids=("ref0", "pos1", "neg1", "neg2", "neg3"),
    )
    refs, instr, cands, pos_idx, target_text = build_cirr_listwise_sample(
        q, ["ref0", "pos1", "neg1", "neg2", "neg3", "extra"], window_size=4, rng=random.Random(42)
    )
    assert refs == ["ref0"] and instr == "make it blue"
    assert len(cands) == 4 and "pos1" in cands and "ref0" not in cands
    assert target_text.startswith(f"[{pos_idx + 1}] > ")

    class _FakeTok:
        eos_token = "</s>"

        def __call__(self, text, add_special_tokens=False, return_tensors="pt"):
            return {"input_ids": torch.tensor([[101, 102, 103]])}

    class _FakeProc:
        tokenizer = _FakeTok()

        def apply_chat_template(self, conv, tokenize=False, add_generation_prompt=True):
            return "prompt"

        def __call__(self, text, images, padding=True, return_tensors="pt"):
            return {
                "input_ids": torch.tensor([[1, 2, 3, 4]]),
                "attention_mask": torch.tensor([[1, 1, 1, 1]]),
                "mm_token_type_ids": torch.tensor([[0, 1, 1, 0]]),
            }

    img = Image.new("RGB", (8, 8), (0, 0, 0))
    batch = build_listwise_sft_example(_FakeProc(), [img], instr, [img] * 4, target_text)
    assert batch["input_ids"].tolist() == [[1, 2, 3, 4, 101, 102, 103]]
    assert batch["labels"].tolist() == [[-100, -100, -100, -100, 101, 102, 103]]
    assert batch["attention_mask"].tolist() == [[1, 1, 1, 1, 1, 1, 1]]
    assert batch["mm_token_type_ids"].tolist() == [[0, 1, 1, 0, 0, 0, 0]]


def test_p0_cirr_train_dev_split_and_group_eval():
    from pathlib import Path
    from training.datasets import Query, RetrievalData
    from training.datasets.cirr import split_cirr_train_dev
    from training.evaluate import evaluate_by_group

    qs = [
        Query(f"q{i}", ("r1",) if i % 2 == 0 else ("r1", "r2"), "edit", positive_ids=(f"p{i}",), group="Swap" if i < 5 else "Negation")
        for i in range(10)
    ]
    data = RetrievalData(qs, {f"p{i}": Path(f"p{i}.png") for i in range(10)}, "train", "cirr")
    tr, dv = split_cirr_train_dev(data, dev_size=3, seed=42)
    assert len(tr.queries) == 7 and len(dv.queries) == 3
    assert set(q.query_id for q in tr.queries).isdisjoint(q.query_id for q in dv.queries)

    preds = {f"q{i}": [f"p{i}" if i % 2 == 0 else "miss", f"p{i}"] for i in range(10)}
    bd = evaluate_by_group(preds, qs, ks=(1, 10, 20, 30, 50))
    assert bd["oracle_hit"]["Hit@20"] == 1.0
    assert bd["by_num_refs"]["1_image"]["Hit@1"] == 1.0
    assert bd["by_num_refs"]["2_images"]["Hit@1"] == 0.0
    assert set(bd["by_category"].keys()) == {"Swap", "Negation"}


def test_p1_lce_grad_cache_matches_direct_backward():
    import random
    import torch
    from training.datasets import Query
    from training.train_stage2_qwen3_lce import grad_cache_lce_step, lce_loss, sample_lce_group

    q = Query("q1", ("r0",), "make red", positive_ids=("p1",), subset_ids=("r0", "p1", "s1", "s2"))
    group = sample_lce_group(q, ["m1", "m2", "p1", "m3", "m4", "m5", "m6"], ["r0", "p1", "g1", "g2"], num_negatives=7, rng=random.Random(42))
    assert len(group) == 8 and group[0] == "p1" and "r0" not in group and len(set(group)) == 8

    torch.manual_seed(0)
    x = torch.randn(8, 6)
    w_direct = torch.nn.Linear(6, 1)
    w_cache = torch.nn.Linear(6, 1)
    w_cache.load_state_dict(w_direct.state_dict())

    loss_direct = lce_loss(w_direct(x).squeeze(-1))
    loss_direct.backward()

    loss_cache = grad_cache_lce_step(lambda idxs: w_cache(x[idxs]).squeeze(-1), list(range(8)), micro_batch=2)
    assert abs(loss_cache - float(loss_direct.detach())) < 1e-6
    assert torch.allclose(w_direct.weight.grad, w_cache.weight.grad, atol=1e-6)
    assert torch.allclose(w_direct.bias.grad, w_cache.bias.grad, atol=1e-6)


def test_two_image_prompt_labeling(tmp_path):
    import torch
    from PIL import Image
    from ml.reranker import Qwen3VLReranker
    from ml.retriever import Qwen3VLRetriever
    from training.datasets import Query

    class _MockProc:
        def __init__(self):
            self.seen_convs = []

        def apply_chat_template(self, conv, tokenize=False, add_generation_prompt=True):
            self.seen_convs.append(conv)
            return "txt"

        def __call__(self, text, images=None, padding=True, return_tensors="pt"):
            return {"input_ids": torch.tensor([[1, 2]]), "attention_mask": torch.tensor([[1, 1]])}

    class _MockEmb(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1))

        def forward(self, input_ids, attention_mask, return_dict=True):
            return type("Out", (), {"last_hidden_state": torch.ones(len(input_ids), 2, 8)})()

    img1, img2 = tmp_path / "a.png", tmp_path / "b.png"
    Image.new("RGB", (8, 8), (1, 2, 3)).save(img1)
    Image.new("RGB", (8, 8), (4, 5, 6)).save(img2)
    gallery = {"a": img1, "b": img2}

    proc = _MockProc()
    ret = Qwen3VLRetriever(_MockEmb(), proc, embed_dim=8, label_multi_images=True)
    ret.encode_queries([
        Query("q1", ("a",), "edit single"),
        Query("q2", ("a", "b"), "pair <img1> with <img2>"),
    ], gallery, batch_size=2)
    c1, c2 = proc.seen_convs[0][0]["content"], proc.seen_convs[1][0]["content"]
    assert [x.get("text") for x in c1 if "text" in x] == ["Find the target image matching this modification: edit single"]
    assert [x.get("text") for x in c2 if "text" in x] == ["<img1>: ", "<img2>: ", "Find the target image matching this modification: pair <img1> with <img2>"]

    rer = Qwen3VLReranker(_MockEmb(), proc, yes_token_id=1, no_token_id=2, label_multi_images=True)
    r1 = rer.build_pair_conversation("edit single", 1)[1]["content"]
    r2 = rer.build_pair_conversation("pair <img1> with <img2>", 2)[1]["content"]
    assert [x.get("text") for x in r1 if "text" in x][:2] == [f"<Instruct>: {rer.instruct}\n<Query>: ", "edit single\n<Document>: "]
    assert [x.get("text") for x in r2 if "text" in x] == [f"<Instruct>: {rer.instruct}\n<Query>: ", "<img1>: ", "<img2>: ", "pair <img1> with <img2>\n<Document>: "]


def test_prune_qwen_reranker_vocab_lossless_bpe_and_logits():
    import torch
    from tokenizers import Tokenizer
    from tokenizers.models import BPE
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedConfig, PreTrainedTokenizerFast
    from ml.reranker import prune_qwen_reranker_vocab

    vocab = {"y": 0, "e": 1, "s": 2, "ye": 3, "yes": 4, "n": 5, "o": 6, "no": 7, "x": 8, "z": 9, "w": 10, "<|img|>": 11}
    tok = Tokenizer(BPE(vocab=vocab, merges=[("y", "e"), ("ye", "s"), ("n", "o")]))
    tok.pre_tokenizer = Whitespace()
    tok.add_special_tokens(["<|img|>"])
    fast_tok = PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<|img|>")

    class _FakeLM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = PreTrainedConfig(vocab_size=12, tie_word_embeddings=True, image_token_id=11)
            self.embed = torch.nn.Embedding(12, 4)
            self.head = torch.nn.Linear(4, 12, bias=False)
            torch.manual_seed(0)
            with torch.no_grad():
                self.embed.weight.copy_(torch.randn(12, 4))
            self.head.weight = self.embed.weight

        def get_input_embeddings(self):
            return self.embed

        def set_input_embeddings(self, new_emb):
            self.embed = new_emb

        def get_output_embeddings(self):
            return self.head

        def set_output_embeddings(self, new_head):
            self.head = new_head

        def forward(self, input_ids):
            return self.head(self.embed(input_ids))

    model = _FakeLM()
    old_yes, old_no = fast_tok.encode("yes")[0], fast_tok.encode("no")[0]
    old_ids = torch.tensor([fast_tok.encode("y e <|img|>")])
    old_logits = model(old_ids)[0, -1]
    old_diff = float((old_logits[old_yes] - old_logits[old_no]).detach())

    # Keep first 8 BPE IDs (0..7) + special token <|img|> (11) -> drops x,z,w (8,9,10) -> new size 9
    new_size = prune_qwen_reranker_vocab(model, fast_tok, keep_bpe_tokens=8)
    assert new_size == 9
    assert model.config.vocab_size == 9
    assert model.config.image_token_id == 8  # old ID 11 remapped to index 8
    new_yes, new_no = fast_tok.encode("yes")[0], fast_tok.encode("no")[0]
    new_ids = torch.tensor([fast_tok.encode("y e <|img|>")])
    assert new_ids.tolist() == [[0, 1, 8]]
    new_logits = model(new_ids)[0, -1]
    new_diff = float(new_logits[new_yes] - new_logits[new_no])
    assert abs(old_diff - new_diff) < 1e-5


def test_stage2_pointwise_bce_and_skip_top_k():
    import random
    from types import SimpleNamespace
    from training.train_stage2_qwen3_lce import grad_cache_lce_step, pointwise_bce_loss, sample_lce_group

    scores = torch.tensor([[2.0, -1.0, -1.5, -2.0]], requires_grad=True)
    loss = pointwise_bce_loss(scores)
    loss.backward()
    assert scores.grad[0, 0] < 0 and (scores.grad[0, 1:] > 0).all()

    q = SimpleNamespace(positive_ids=["pos"], reference_ids=["ref"], subset_ids=["sub1"])
    group = sample_lce_group(q, ["fn0", "fn1", "neg2", "neg3"], ["g0", "g1"], num_negatives=2, rng=random.Random(0), skip_top_k=2)
    assert group[0] == "pos" and "fn0" not in group and "fn1" not in group
    mixed = sample_lce_group(q, ["h0", "h1", "h2", "h3", "h4"], ["g0", "g1", "g2"], num_negatives=5, rng=random.Random(0), skip_top_k=1, num_random=2)
    assert len(mixed) == 6 and mixed[0] == "pos" and sum(1 for x in mixed[1:] if x in {"g0", "g1", "g2"}) == 2

    # GradCache pointwise_bce matches direct backward
    w_direct = torch.nn.Linear(4, 1, bias=False)
    w_cache = torch.nn.Linear(4, 1, bias=False)
    with torch.no_grad():
        w_cache.weight.copy_(w_direct.weight)
    xs = torch.randn(4, 4)
    pointwise_bce_loss(w_direct(xs).squeeze(-1)).backward()
    grad_cache_lce_step(lambda idx: w_cache(xs[idx]).squeeze(-1), [0, 1, 2, 3], micro_batch=2, loss_type="pointwise_bce")
    assert torch.allclose(w_direct.weight.grad, w_cache.weight.grad, atol=1e-5)

    # GradCache teacher distillation matches direct backward
    from training.train_stage2_qwen3_lce import distill_loss, rerank_combo_loss, sample_clean_cirr_group
    w_direct.zero_grad(); w_cache.zero_grad()
    t_scores = torch.tensor([3.0, 1.0, -1.0, -2.0])
    distill_loss(w_direct(xs).squeeze(-1), t_scores).backward()
    grad_cache_lce_step(lambda idx: w_cache(xs[idx]).squeeze(-1), [0, 1, 2, 3], micro_batch=2, teacher_scores=t_scores)
    assert torch.allclose(w_direct.weight.grad, w_cache.weight.grad, atol=1e-5)

    # Combo loss (BCE + gated KL + top-2 hinge) GradCache equivalence & clean CIRR group sampling
    w_direct.zero_grad(); w_cache.zero_grad()
    s0_ok = torch.tensor([2.5, 0.5, -1.0, -2.0])
    rerank_combo_loss(w_direct(xs).squeeze(-1), s0_ok).backward()
    grad_cache_lce_step(lambda idx: w_cache(xs[idx]).squeeze(-1), [0, 1, 2, 3], micro_batch=2, loss_type="combo", base_scores=s0_ok)
    assert torch.allclose(w_direct.weight.grad, w_cache.weight.grad, atol=1e-5)

    q_cirr = SimpleNamespace(positive_ids=["pos"], reference_ids=["ref"], subset_ids=["s1", "s2", "s3", "s4"])
    cg = sample_clean_cirr_group(q_cirr, [], ["g0", "g1", "g2"], num_negatives=5, rng=random.Random(0))
    assert len(cg) == 6 and cg[0] == "pos" and "ref" not in cg and sum(1 for x in cg[1:] if x in {"s1", "s2", "s3", "s4"}) == 4

    import pytest
    with pytest.raises(ValueError, match="load_in_4bit"):
        Qwen3VLReranker.from_pretrained("dummy", device="cpu", load_in_4bit=True)

    from training.train_stage1_qwen3 import sample_mined_batch_targets
    qs = [SimpleNamespace(query_id="q1", positive_ids=["p1"], reference_ids=["r1"], subset_ids=["s1"])]
    tids = sample_mined_batch_targets(qs, 2, random.Random(0), mined_map={"q1": ["fn0", "fn1", "fn2", "hn3", "hn4"]}, skip_top_k=3)
    assert tids[0] == "p1" and "fn0" not in tids and "fn2" not in tids and ("hn3" in tids or "hn4" in tids)
