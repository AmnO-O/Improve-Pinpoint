"""Comprehensive CPU tests for all optimal patches (Core, Stage 2, Stage 1, PinPoint S1/S2)."""
from __future__ import annotations

import ast
import inspect
import json
import math
import random
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
from PIL import Image
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import Whitespace

from ml.pipeline import _temp_softmax, fuse_and_rerank
from ml.reranker import (
    LightOnListwiseReranker,
    prune_qwen_reranker_vocab,
    prune_vocab_for_4b,
)
from training.datasets import Query
from training.encode_pinpoint_private_s1 import _download_one
from training.rerank_pinpoint_private_s2 import _compute_s1_top_k
from training.stage2_public_loss import (
    LossConfig,
    align_teacher_logits,
    build_public_slate,
    grad_cache_public_step,
    public_list_loss,
)
from training.train_stage1_qwen3 import (
    all_gather_with_grad,
    fp32_infonce_loss,
    grad_cache_step,
)
from training.train_stage2_qwen3_lce import sample_clean_cirr_group

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. ml.pipeline.fuse_and_rerank
# ---------------------------------------------------------------------------


def test_fuse_and_rerank_temp_softmax_math_and_stability():
    cids = ["c0", "c1", "c2", "c3"]
    s1 = [0.85, 0.80, 0.70, 0.40]
    logits = [1.0, 5.0, 2.0, -3.0]
    alpha, t1, t2 = 0.15, 0.12, 5.0

    p1 = torch.softmax(torch.tensor(s1, dtype=torch.float32) / t1, dim=0)
    p2 = torch.softmax(torch.tensor(logits, dtype=torch.float32) / t2, dim=0)
    expected_scores = (alpha * p1 + (1.0 - alpha) * p2).tolist()
    expected_order = [cid for _, cid in sorted(zip(expected_scores, cids), key=lambda x: (-x[0], x[1]))]

    got = fuse_and_rerank(
        cids, s1, rerank_logits=logits, alpha=alpha, fusion_mode="temp_softmax", t1=t1, t2=t2
    )
    assert got == expected_order
    assert math.isclose(sum(_temp_softmax(s1, t1)), 1.0, abs_tol=1e-6)

    # Stability with huge / extreme logits (no NaN/Inf)
    huge_logits = [1e4, 1e4 + 5.0, -1e4, -1e9]
    huge_s1 = [1e4, 1e4 - 0.5, 0.0, -1e9]
    stable_p = _temp_softmax(huge_logits, t2)
    assert all(math.isfinite(x) for x in stable_p)
    assert math.isclose(sum(stable_p), 1.0, abs_tol=1e-6)
    got_huge = fuse_and_rerank(
        cids, huge_s1, rerank_logits=huge_logits, alpha=0.15, fusion_mode="temp_softmax", t1=0.12, t2=5.0
    )
    assert got_huge[0] == "c1"
    assert got_huge[-1] == "c3"


def test_fuse_and_rerank_logits_avoid_sigmoid_clip_loss():
    """Passing raw logits via scores_are_logits=True or rerank_logits preserves ordering above float32 sigmoid saturation."""
    cids = ["sat_high", "sat_higher", "neg"]
    s1 = [0.5, 0.5, 0.5]  # tied Stage 1 scores
    raw_logits = [20.0, 25.0, -25.0]

    # Sigmoid in float32 saturates both 20.0 and 25.0 to 1.0 -> clip(1-1e-6) ties them
    probs = [float(torch.sigmoid(torch.tensor(x))) for x in raw_logits]
    assert probs[0] == probs[1] == 1.0

    # With rerank_logits / scores_are_logits=True, sat_higher (25.0) strictly beats sat_high (20.0)
    out_kw = fuse_and_rerank(cids, s1, rerank_logits=raw_logits, alpha=0.15, fusion_mode="temp_softmax", t1=0.12, t2=5.0)
    out_flag = fuse_and_rerank(cids, s1, raw_logits, alpha=0.15, fusion_mode="temp_softmax", t1=0.12, t2=5.0, scores_are_logits=True)
    assert out_kw == ["sat_higher", "sat_high", "neg"]
    assert out_flag == ["sat_higher", "sat_high", "neg"]


def test_fuse_and_rerank_backward_compat_z_logit_and_weights():
    cids = ["a", "b", "c"]
    s1 = [0.9, 0.5, 0.1]
    probs = [0.2, 0.9, 0.1]
    tail = ["t1", "a", "t2"]

    # Default fusion_mode="z_logit"
    out_default = fuse_and_rerank(cids, s1, probs, alpha=0.5, tail_ids=tail)
    out_explicit = fuse_and_rerank(cids, s1, probs, alpha=0.5, tail_ids=tail, fusion_mode="z_logit")
    assert out_default == out_explicit
    assert out_default[-2:] == ["t1", "t2"]
    assert len(out_default) == 5  # duplicate "a" in tail_ids deduplicated

    # 5-feature linear fusion_weights
    out_lin = fuse_and_rerank(cids, s1, probs, fusion_weights=[1.0, 0.0, 0.5, 0.0, 0.0])
    assert out_lin == ["a", "b", "c"]

    with pytest.raises(ValueError, match="Unsupported fusion_mode"):
        fuse_and_rerank(cids, s1, probs, fusion_mode="bad_mode")
    with pytest.raises(ValueError, match="temperature must be positive"):
        fuse_and_rerank(cids, s1, probs, fusion_mode="temp_softmax", t1=0.0)


# ---------------------------------------------------------------------------
# 2. ml.reranker: prune_vocab_for_4b / LightOnListwiseReranker
# ---------------------------------------------------------------------------


def _make_mock_tokenizer_and_model(vocab_size: int = 40, hidden: int = 8, tied: bool = True, with_bias: bool = False):
    vocab = {"y": 0, "e": 1, "s": 2, "ye": 3, "n": 4, "o": 5}
    for i in range(6, vocab_size - 4):
        vocab[f"tok_{i}"] = i
    vocab["yes"] = vocab_size - 4
    vocab["no"] = vocab_size - 3
    vocab["<eos>"] = vocab_size - 2
    vocab["<img_tok>"] = vocab_size - 1
    merges = [("y", "e"), ("ye", "s"), ("n", "o")]
    tok_backend = Tokenizer(BPE(vocab=vocab, merges=merges))
    tok_backend.pre_tokenizer = Whitespace()
    tok_backend.add_special_tokens(["<eos>", "<img_tok>"])

    class MockFastTokenizer:
        def __init__(self, backend):
            self._tokenizer = backend
            self.vocab_size = vocab_size
            self.eos_token_id = vocab_size - 2

        def encode(self, text, add_special_tokens=False):
            return self._tokenizer.encode(text, add_special_tokens=add_special_tokens).ids

    class MockVLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(vocab_size, hidden)
            self.head = nn.Linear(hidden, vocab_size, bias=with_bias)
            with torch.no_grad():
                for i in range(vocab_size):
                    self.embed.weight[i] = float(i)
                    self.head.weight[i] = float(i + 1000)
                if with_bias:
                    self.head.bias.copy_(torch.arange(vocab_size, dtype=torch.float32))
            if tied:
                self.head.weight = self.embed.weight
            # Deliberately set top-level tie_word_embeddings=False (like composite VLM configs)
            self.config = SimpleNamespace(
                vocab_size=vocab_size,
                tie_word_embeddings=False,
                eos_token_id=vocab_size - 2,
                image_token_id=vocab_size - 1,
                text_config=SimpleNamespace(vocab_size=vocab_size, eos_token_id=vocab_size - 2),
            )
            self.generation_config = SimpleNamespace(eos_token_id=[vocab_size - 2])

        def get_input_embeddings(self):
            return self.embed

        def set_input_embeddings(self, mod):
            self.embed = mod

        def get_output_embeddings(self):
            return self.head

        def set_output_embeddings(self, mod):
            self.head = mod

    tok = MockFastTokenizer(tok_backend)
    proc = SimpleNamespace(tokenizer=tok, image_token_id=vocab_size - 1)
    return MockVLM(), proc


def test_prune_vocab_for_4b_tied_and_untied():
    assert prune_vocab_for_4b is prune_qwen_reranker_vocab

    # Case A: Tied weights stay tied even when model.config.tie_word_embeddings is False
    model_tied, proc_tied = _make_mock_tokenizer_and_model(vocab_size=40, hidden=8, tied=True)
    orig_yes_emb = model_tied.get_input_embeddings().weight[36].clone()
    new_v = prune_vocab_for_4b(model_tied, proc_tied, keep_bpe_tokens=10)
    # Kept: 0..9 (10) + yes(36) + no(37) + <eos>(38) + <img_tok>(39) = 14
    assert new_v == 14
    assert model_tied.get_input_embeddings().weight.shape == (14, 8)
    assert model_tied.get_output_embeddings().weight.shape == (14, 8)
    assert model_tied.get_output_embeddings().weight is model_tied.get_input_embeddings().weight
    yes_new_id = proc_tied.tokenizer.encode("yes", add_special_tokens=False)[0]
    no_new_id = proc_tied.tokenizer.encode("no", add_special_tokens=False)[0]
    assert torch.equal(model_tied.get_input_embeddings().weight[yes_new_id], orig_yes_emb)
    assert yes_new_id != no_new_id
    assert model_tied.config.vocab_size == 14
    assert model_tied.config.text_config.vocab_size == 14
    assert model_tied.config.image_token_id == 13
    assert model_tied.generation_config.eos_token_id == [12]

    # Case B: Untied weights slice BOTH embed_tokens and lm_head independently (including bias)
    model_untied, proc_untied = _make_mock_tokenizer_and_model(vocab_size=40, hidden=8, tied=False, with_bias=True)
    orig_emb_36 = model_untied.get_input_embeddings().weight[36].clone()
    orig_head_36 = model_untied.get_output_embeddings().weight[36].clone()
    orig_bias_36 = model_untied.get_output_embeddings().bias[36].clone()
    new_v_u = prune_vocab_for_4b(model_untied, proc_untied, keep_bpe_tokens=10)
    assert new_v_u == 14
    assert model_untied.get_input_embeddings().weight.shape == (14, 8)
    assert model_untied.get_output_embeddings().weight.shape == (14, 8)
    assert model_untied.get_output_embeddings().weight is not model_untied.get_input_embeddings().weight
    yes_id_u = proc_untied.tokenizer.encode("yes", add_special_tokens=False)[0]
    assert torch.equal(model_untied.get_input_embeddings().weight[yes_id_u], orig_emb_36)
    assert torch.equal(model_untied.get_output_embeddings().weight[yes_id_u], orig_head_36)
    assert torch.equal(model_untied.get_output_embeddings().bias[yes_id_u], orig_bias_36)


def test_lighton_listwise_reranker_no_nameerror_and_return_logits(tmp_path):
    dummy_model = nn.Linear(4, 4)
    dummy_proc = SimpleNamespace()
    with patch("transformers.AutoProcessor.from_pretrained", return_value=dummy_proc), patch(
        "transformers.AutoModelForImageTextToText.from_pretrained", return_value=dummy_model
    ):
        reranker = LightOnListwiseReranker.from_pretrained("dummy/lighton", device="cpu", window_size=3, stride=1)
    assert isinstance(reranker, LightOnListwiseReranker)

    # Create tiny test images
    img_paths = []
    for i in range(4):
        p = tmp_path / f"img_{i}.jpg"
        Image.new("RGB", (8, 8), color=(i * 50, 10, 10)).save(p)
        img_paths.append(p)

    # Single candidate edge case
    assert reranker.score_candidates([img_paths[0]], "test", [img_paths[1]], return_logits=False) == [0.5]
    assert reranker.score_candidates([img_paths[0]], "test", [img_paths[1]], return_logits=True) == [0.0]

    # Multi-candidate return_logits=True matches torch.logit(prob)
    reranker._rank_window = lambda refs, inst, cands: list(reversed(range(len(cands))))
    probs = reranker.score_candidates([img_paths[0]], "test", img_paths[1:], return_logits=False)
    logits = reranker.score_candidates([img_paths[0]], "test", img_paths[1:], return_logits=True)
    assert len(probs) == len(logits) == 3
    for p, l in zip(probs, logits):
        assert math.isclose(l, float(torch.logit(torch.tensor(p))), abs_tol=1e-5)


# ---------------------------------------------------------------------------
# 3. CLI defaults, label_multi_images=True, and failed-image masking
# ---------------------------------------------------------------------------


def _extract_argparse_defaults(script_path: Path) -> dict[str, object]:
    tree = ast.parse(script_path.read_text(encoding="utf-8"))
    defaults: dict[str, object] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument":
            if not node.args or not isinstance(node.args[0], ast.Constant):
                continue
            flag = str(node.args[0].value)
            for kw in node.keywords:
                if kw.arg == "default":
                    try:
                        defaults[flag] = ast.literal_eval(kw.value)
                    except Exception:
                        defaults[flag] = ast.unparse(kw.value)
    return defaults


def test_cli_defaults_and_label_multi_images():
    cirr_defaults = _extract_argparse_defaults(REPO_ROOT / "training" / "predict_cirr_public.py")
    assert cirr_defaults["--fusion-mode"] == "temp_softmax"
    assert cirr_defaults["--t1"] == 0.12
    assert cirr_defaults["--t2"] == 5.0
    assert cirr_defaults["--prune-vocab"] == 0

    pp_s2_defaults = _extract_argparse_defaults(REPO_ROOT / "training" / "rerank_pinpoint_private_s2.py")
    assert pp_s2_defaults["--fusion-mode"] == "temp_softmax"
    assert pp_s2_defaults["--t1"] == 0.12
    assert pp_s2_defaults["--t2"] == 5.0
    assert pp_s2_defaults["--prune-vocab"] == 0

    s2_train_defaults = _extract_argparse_defaults(REPO_ROOT / "training" / "train_stage2_qwen3_lce.py")
    assert s2_train_defaults["--loss-mode"] == "public_list"
    assert s2_train_defaults["--prune-vocab"] == 0
    assert s2_train_defaults["--slate-size"] == 10
    assert s2_train_defaults["--top-c"] == 50

    s1_train_defaults = _extract_argparse_defaults(REPO_ROOT / "training" / "train_stage1_qwen3.py")
    assert s1_train_defaults["--max-pixels"] == "448 * 448"

    # Verify label_multi_images=True is enabled in both PinPoint private S1 and S2
    s1_src = (REPO_ROOT / "training" / "encode_pinpoint_private_s1.py").read_text(encoding="utf-8")
    s2_src = (REPO_ROOT / "training" / "rerank_pinpoint_private_s2.py").read_text(encoding="utf-8")
    assert "label_multi_images=True" in s1_src
    assert "label_multi_images=True" in s2_src


def test_pinpoint_failed_image_masking_and_no_dummy_jpeg(tmp_path):
    # 1. _download_one fails cleanly without writing a 64x64 dummy gray JPEG
    out_p = tmp_path / "bad.jpg"
    with patch("urllib.request.urlopen", side_effect=OSError("HTTP 404")):
        img_id, ok = _download_one(("img_bad", "http://example.invalid/bad.jpg", out_p))
    assert img_id == "img_bad" and ok is False
    assert not out_p.exists()

    # 2. _compute_s1_top_k masks both explicit failed_g and zero-norm gallery embeddings with -1e9
    g_ids = ["g_ok1", "g_ref", "g_failed", "g_zero", "g_ok2"]
    g_emb = torch.tensor(
        [
            [1.0, 0.0, 0.0, 0.0],  # g_ok1 (matches query)
            [1.0, 0.0, 0.0, 0.0],  # g_ref (reference -> masked)
            [1.0, 0.0, 0.0, 0.0],  # g_failed (in failed_g -> masked)
            [0.0, 0.0, 0.0, 0.0],  # g_zero (zero norm -> masked)
            [0.2, 0.9, 0.0, 0.0],  # g_ok2 (valid)
        ],
        dtype=torch.float32,
    )
    q_emb = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    queries = [Query(query_id="q0", reference_ids=("g_ref",), instruction="find match")]
    preds, scores = _compute_s1_top_k(queries, q_emb, g_ids, g_emb, failed_g={"g_failed"}, k=5, device="cpu")
    assert preds["q0"][:2] == ["g_ok1", "g_ok2"]
    assert set(preds["q0"][2:]) == {"g_ref", "g_failed", "g_zero"}
    assert all(sc <= -1e8 for sc in scores["q0"][2:])

    # 3. Fusion masking pushes failed S2 candidate to bottom
    fused = fuse_and_rerank(
        ["c_fail", "c_good1", "c_good2"],
        [-1e9, 0.6, 0.8],
        [-1e9, 2.0, 1.0],
        alpha=0.15,
        fusion_mode="temp_softmax",
        t1=0.12,
        t2=5.0,
        scores_are_logits=True,
    )
    assert fused[-1] == "c_fail"


# ---------------------------------------------------------------------------
# 4. training.stage2_public_loss & training.train_stage2_qwen3_lce
# ---------------------------------------------------------------------------


def test_public_list_loss_unknown_mask_zero_grad_and_kd():
    logits = torch.tensor([[2.0, -1.0, 0.5, 99.0, -99.0]], requires_grad=True)
    labels = torch.tensor([[1, 0, 0, -1, -1]])
    loss, parts = public_list_loss(logits, labels)
    loss.backward()
    assert torch.isfinite(loss)
    # Unknown (-1) slots must have exact 0.0 gradient
    assert logits.grad[0, 3].item() == 0.0
    assert logits.grad[0, 4].item() == 0.0
    assert logits.grad[0, 0].item() < 0.0  # positive wants higher logit

    # Changing unknown logits must not change loss value at all
    logits2 = torch.tensor([[2.0, -1.0, 0.5, -1234.0, 5678.0]], requires_grad=True)
    loss2, _ = public_list_loss(logits2, labels)
    assert torch.allclose(loss.detach(), loss2.detach(), atol=1e-7)

    # Gated teacher KD: gate opens when min(t_pos) - max(t_neg) >= teacher_gate_margin
    cfg_kd = LossConfig(distill=0.5, teacher_gate_margin=0.5)
    t_good = torch.tensor([[3.0, 0.0, 1.0, 50.0, -50.0]])  # gap = 3 - 1 = 2 >= 0.5
    t_bad = torch.tensor([[0.5, 1.0, 0.0, 50.0, -50.0]])   # gap = 0.5 - 1 = -0.5 < 0.5
    _, parts_good = public_list_loss(logits.detach().requires_grad_(True), labels, teacher_logits=t_good, cfg=cfg_kd)
    _, parts_bad = public_list_loss(logits.detach().requires_grad_(True), labels, teacher_logits=t_bad, cfg=cfg_kd)
    assert parts_good["gate_fraction"].item() == 1.0
    assert parts_bad["gate_fraction"].item() == 0.0
    assert parts_bad["distill"].item() == 0.0

    # align_teacher_logits joins by ID
    aligned = align_teacher_logits(["b", "a"], ["a", "c", "b"], [1.5, 9.9, -2.0])
    assert aligned == [-2.0, 1.5]


def test_grad_cache_public_step_dropout_parity():
    torch.manual_seed(123)
    xs = torch.randn(10, 16)
    labels = [1, 0, 0, -1, 0, 1, 0, -1, 0, 0]

    def make_net():
        return nn.Sequential(nn.Linear(16, 16), nn.Dropout(0.3), nn.ReLU(), nn.Linear(16, 1))

    net_direct = make_net()
    net_cache = make_net()
    net_cache.load_state_dict(net_direct.state_dict())
    net_direct.train()
    net_cache.train()

    # Single-pass reference chunked identically to GradCache so RNG draw order matches
    torch.manual_seed(777)
    scores_list = []
    for i in range(0, 10, 2):
        scores_list.append(net_direct(xs[i : i + 2]).squeeze(-1))
    s_direct = torch.cat(scores_list, dim=0)
    loss_direct, _ = public_list_loss(s_direct[None, :], torch.tensor([labels]))
    loss_direct.backward()

    # Two-pass GradCache with RNG replay
    torch.manual_seed(777)
    loss_cache, _ = grad_cache_public_step(
        lambda idxs: net_cache(xs[idxs]).squeeze(-1),
        list(range(10)),
        labels,
        micro_batch=2,
        device="cpu",
    )

    assert torch.allclose(loss_direct.detach(), loss_cache, atol=1e-6)
    max_diff = 0.0
    for p1, p2 in zip(net_direct.parameters(), net_cache.parameters()):
        diff = (p1.grad - p2.grad).abs().max().item()
        max_diff = max(max_diff, diff)
    assert max_diff < 1e-5, f"GradCache public step dropout grad mismatch: max_diff={max_diff}"


def test_sample_clean_cirr_group_k10_strict_ref_exclusion_and_labels():
    q = SimpleNamespace(
        positive_ids=["pos1"],
        reference_ids=["ref1", "ref2"],
        subset_ids=["ref1", "pos1", "sub1", "sub2"],
    )
    # Include ref1/ref2 in mined_cands and gallery too to verify strict exclusion
    mined = ["ref1", "pos1"] + [f"top{i}" for i in range(1, 11)] + [f"mid{i}" for i in range(11, 51)] + ["ref2", "tail51"]
    gallery = ["ref1", "ref2", "pos1"] + [f"g{i}" for i in range(30)]

    # Default K=10 slate with return_labels=True
    cids, labels = sample_clean_cirr_group(
        q, mined, gallery, slate_size=10, rng=random.Random(42), return_labels=True, unverified_mined_as_unknown=False
    )
    assert len(cids) == 10 and len(labels) == 10
    assert len(set(cids)) == 10
    assert "ref1" not in cids and "ref2" not in cids
    assert "pos1" in cids
    assert labels[cids.index("pos1")] == 1
    assert sum(1 for l in labels if l == 0) == 9
    # Must draw from S1 Top 1-10 and S1 Top 11-50 as well as subset_ids
    assert any(c.startswith("top") for c in cids)
    assert any(c.startswith("mid") for c in cids)
    assert any(c.startswith("sub") for c in cids)

    # unverified_mined_as_unknown=True marks subset_ids as 0 and unverified mined as -1
    cids_u, labels_u = sample_clean_cirr_group(
        q, mined, gallery, slate_size=10, rng=random.Random(42), return_labels=True, unverified_mined_as_unknown=True
    )
    for c, l in zip(cids_u, labels_u):
        if c == "pos1":
            assert l == 1
        elif c in {"sub1", "sub2"}:
            assert l == 0
        else:
            assert l == -1

    # Also test build_public_slate directly
    slate = build_public_slate(
        dataset="cirr",
        split="train",
        positive_ids=["pos1"],
        negative_ids=["sub1", "sub2", "top1", "top2", "mid11", "mid12", "tail51", "other1", "other2", "ref1"],
        ref_ids=["ref1"],
        group_order=["sub1", "sub2"],
        s1_order=[f"top{i}" for i in range(1, 11)] + [f"mid{i}" for i in range(11, 51)] + ["tail51"],
        k=10,
        seed=0,
    )
    assert len(slate.ids) == 10
    assert "ref1" not in slate.ids
    assert "hard1_10" in slate.origins and "mid11_50" in slate.origins


# ---------------------------------------------------------------------------
# 5. training.train_stage1_qwen3
# ---------------------------------------------------------------------------


def test_stage1_grad_cache_step_dropout_parity_and_scaler():
    torch.manual_seed(42)
    q_x = torch.randn(4, 12)
    t_x = torch.randn(6, 12)
    pos_mask = torch.zeros((4, 6), dtype=torch.bool)
    for i in range(4):
        pos_mask[i, i] = True

    def make_enc():
        return nn.Sequential(nn.Linear(12, 16), nn.Dropout(0.3), nn.ReLU(), nn.Linear(16, 8))

    enc_direct = make_enc()
    enc_cache = make_enc()
    enc_cache.load_state_dict(enc_direct.state_dict())
    enc_direct.train()
    enc_cache.train()

    # Single-pass reference matching chunk draw order
    torch.manual_seed(999)
    q_out = torch.cat([enc_direct(q_x[i : i + 2]) for i in range(0, 4, 2)], dim=0)
    t_out = torch.cat([enc_direct(t_x[i : i + 2]) for i in range(0, 6, 2)], dim=0)
    loss_direct = fp32_infonce_loss(q_out, t_out, pos_mask, temperature=0.07)
    loss_direct.backward()

    # GradCache step with RNG replay
    torch.manual_seed(999)
    loss_cache = grad_cache_step(
        lambda idxs: enc_cache(q_x[idxs]),
        lambda idxs: enc_cache(t_x[idxs]),
        list(range(4)),
        list(range(6)),
        pos_mask,
        temperature=0.07,
        micro_batch=2,
    )

    assert math.isclose(loss_direct.item(), loss_cache, abs_tol=1e-6)
    max_diff = max(
        (p1.grad - p2.grad).abs().max().item()
        for p1, p2 in zip(enc_direct.parameters(), enc_cache.parameters())
    )
    assert max_diff < 1e-5, f"Stage 1 GradCache dropout grad mismatch: max_diff={max_diff}"

    # Verify GradScaler wiring scales gradients by scale factor
    enc_scaled = make_enc()
    enc_scaled.load_state_dict(enc_direct.state_dict())
    enc_scaled.train()

    class MockScaler:
        def scale(self, x):
            return x * 64.0

    torch.manual_seed(999)
    grad_cache_step(
        lambda idxs: enc_scaled(q_x[idxs]),
        lambda idxs: enc_scaled(t_x[idxs]),
        list(range(4)),
        list(range(6)),
        pos_mask,
        temperature=0.07,
        micro_batch=2,
        grad_scaler=MockScaler(),
    )
    for p_ref, p_sc in zip(enc_direct.parameters(), enc_scaled.parameters()):
        assert torch.allclose(p_sc.grad, p_ref.grad * 64.0, atol=1e-4)


def test_stage1_all_gather_single_process_passthrough_and_max_pixels():
    x = torch.randn(3, 8, requires_grad=True)
    y = all_gather_with_grad(x)
    assert y is x
    y.sum().backward()
    assert torch.allclose(x.grad, torch.ones_like(x))

    # Verify max_pixels enforcement code is present in train_stage1_qwen3.main
    src = inspect.getsource(__import__("training.train_stage1_qwen3", fromlist=["main"]).main)
    assert "img_proc.max_pixels = args.max_pixels" in src
    assert 'img_proc.size["longest_edge"] = args.max_pixels' in src
    assert 'torch.amp.GradScaler("cuda", enabled=(dtype == torch.float16))' in src


# ---------------------------------------------------------------------------
# 6. Regression tests for Stage 2 resume, best_adapter, combo sampler, mining,
#    max_pixels inference parity, and s2_rank probs compatibility
# ---------------------------------------------------------------------------


def test_restore_training_state_guards_0step_replays_rng_and_respects_new_lr():
    from training.train_stage1 import make_warmup_cosine_scheduler
    from training.train_stage2_qwen3_lce import restore_training_state

    p = torch.nn.Parameter(torch.randn(4))
    opt = torch.optim.AdamW([p], lr=1e-5)
    sched = make_warmup_cosine_scheduler(opt, total_steps=100, warmup_ratio=0.10)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    rng = random.Random(42)
    for _ in range(10):
        opt.step()
        sched.step()
        rng.random()

    saved_state = {
        "step": 10,
        "optimizer": opt.state_dict(),
        "scheduler": sched.state_dict(),
        "scaler": scaler.state_dict(),
        "rng_state": rng.getstate(),
    }
    expected_next = rng.random()

    # 1. Resuming with total_steps <= start_step must fail fast (never silent 0-step no-op)
    with pytest.raises(ValueError, match="must be greater than resumed step"):
        restore_training_state(saved_state, opt, sched, scaler, total_steps=10, lr=1e-5, rng=random.Random(42), seed=42, rank=0)

    # 2. Resuming with larger total_steps restores exact RNG stream and applies a new --lr
    p2 = torch.nn.Parameter(torch.randn(4))
    opt2 = torch.optim.AdamW([p2], lr=5e-5)
    sched2 = make_warmup_cosine_scheduler(opt2, total_steps=200, warmup_ratio=0.10)
    rng2 = random.Random(42)
    step = restore_training_state(saved_state, opt2, sched2, scaler, total_steps=200, lr=5e-5, rng=rng2, seed=42, rank=0)
    assert step == 10
    assert rng2.random() == expected_next
    assert abs(sched2.base_lrs[0] - 5e-5) < 1e-12
    assert opt2.param_groups[0]["lr"] > 2e-5  # scaled with new 5e-5 base_lr, not old 1e-5

    # 3. On 2-GPU resume, rank 1 must NOT share rank 0's saved rng_state (avoids duplicate slates across GPUs)
    rng_r1 = random.Random(43)
    restore_training_state(saved_state, opt2, sched2, scaler, total_steps=200, lr=5e-5, rng=rng_r1, seed=42, rank=1)
    assert rng_r1.random() != expected_next

    # 4. Legacy checkpoint without rng_state must NOT replay step 0's RNG stream
    legacy_state = {k: v for k, v in saved_state.items() if k != "rng_state"}
    rng_fresh = random.Random(42)
    rng_legacy = random.Random(42)
    restore_training_state(legacy_state, opt2, sched2, scaler, total_steps=200, lr=5e-5, rng=rng_legacy, seed=42, rank=0)
    assert [rng_legacy.random() for _ in range(5)] != [rng_fresh.random() for _ in range(5)]


def test_sample_combo_cirr_group_winning_recipe_and_num_negatives():
    from training.train_stage2_qwen3_lce import sample_combo_cirr_group

    q = SimpleNamespace(
        positive_ids=["pos1"],
        reference_ids=["ref1"],
        subset_ids=["ref1", "pos1", "sub1", "sub2", "sub3", "sub4"],
    )
    mined = [f"top{i}" for i in range(1, 11)] + [f"mid{i}" for i in range(11, 30)]
    gallery = ["ref1", "pos1"] + [f"g{i}" for i in range(20)]

    # Exact winning combo recipe: pos + 3 img_set + 1 ref + 1 mined[10:]
    cids = sample_combo_cirr_group(q, mined, gallery, num_negatives=5, rng=random.Random(7), skip_top_k=10)
    assert len(cids) == 6
    assert cids[0] == "pos1"
    negs = cids[1:]
    assert sum(1 for c in negs if c.startswith("sub")) == 3
    assert "ref1" in negs
    assert sum(1 for c in negs if c.startswith("mid")) == 1
    assert not any(c.startswith("top") for c in negs)

    # Custom num_negatives is strictly respected
    cids_7 = sample_combo_cirr_group(q, mined, gallery, num_negatives=7, rng=random.Random(7), skip_top_k=10)
    assert len(cids_7) == 8

    # use_ref_as_neg=False replaces reference negative with a second mined negative
    cids_noref = sample_combo_cirr_group(q, mined, gallery, num_negatives=5, rng=random.Random(7), skip_top_k=10, use_ref_as_neg=False)
    assert len(cids_noref) == 6 and "ref1" not in cids_noref
    assert sum(1 for c in cids_noref[1:] if c.startswith("mid")) == 2


def test_fuse_and_rerank_reference_similarity_boost():
    cids = ["a", "b", "c"]
    s1 = [0.5, 0.5, 0.4]
    logits = [1.0, 1.0, 0.0]
    # Without ref_scores, "a" and "b" tie -> "a" wins tie-break
    base = fuse_and_rerank(cids, s1, None, alpha=0.15, fusion_mode="temp_softmax", rerank_logits=logits, scores_are_logits=True)
    assert base[0] == "a"
    # With strong ref_scores favoring "b", "b" rises to rank 1
    boosted = fuse_and_rerank(
        cids, s1, None, alpha=0.15, fusion_mode="temp_softmax",
        rerank_logits=logits, scores_are_logits=True,
        ref_scores=[0.1, 0.9, 0.2], ref_weight=0.2,
    )
    assert boosted[0] == "b"
    with pytest.raises(ValueError, match="ref_scores"):
        fuse_and_rerank(cids, s1, None, rerank_logits=logits, scores_are_logits=True, ref_scores=[0.1], ref_weight=0.2)


def test_stage2_trainer_regression_invariants():
    import training.train_stage2_qwen3_lce as s2_mod

    src = inspect.getsource(s2_mod.main)
    # 1. Step 0 must NOT save best_adapter; best_hit1 starts at -1.0
    assert "zs_metrics, best_hit1, history = {}, -1.0, []" in src
    step0_block = src.split("if rank == 0 and args.eval_every <= args.steps:")[1].split("if world_size > 1:")[0]
    assert "best_adapter" not in step0_block
    # 2. Resuming re-enables gradient checkpointing
    resume_block = src.split("if args.resume_from:")[1].split("else:")[0]
    assert "gradient_checkpointing_enable" in resume_block
    assert "enable_input_require_grads" in resume_block
    # 3. Missing mined queries warn and 0% teacher alignment raises instead of silent drop
    assert "missing from mined_map" in src
    assert "Teacher distillation matched 0/" in src
    # 4. Mining supports --stage1-model instead of hardcoding Qwen3 base
    mine_src = inspect.getsource(s2_mod.mine_stage1_candidates)
    assert "Qwen3ModelConfig(name=model_name)" in mine_src


def test_retriever_from_pretrained_applies_max_pixels():
    from ml.retriever import Qwen3VLRetriever

    fake_img_proc = SimpleNamespace(max_pixels=12845056, size={"longest_edge": 12845056})
    fake_proc = SimpleNamespace(image_processor=fake_img_proc, tokenizer=SimpleNamespace(padding_side="right"))

    class FakeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))

    with patch("transformers.AutoProcessor.from_pretrained", return_value=fake_proc) as p_mock, \
         patch("transformers.AutoModel.from_pretrained", return_value=FakeModel()):
        ret = Qwen3VLRetriever.from_pretrained("Alibaba-NLP/core-emb-2b", device="cpu", max_pixels=448 * 448)
        assert ret is not None
        assert fake_img_proc.max_pixels == 448 * 448
        assert fake_img_proc.size["longest_edge"] == 448 * 448
        assert p_mock.call_args.kwargs.get("max_pixels") == 448 * 448


def test_rerank_worker_saves_both_logits_and_probs(tmp_path):
    from ml.config import RerankerConfig
    from training.predict_cirr_public import _rerank_worker

    class FakeReranker(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(2))

        def score_candidates(self, ref_paths, instruction, cand_paths, batch_size=2, return_logits=False):
            assert return_logits is True
            return [2.0, -2.0]

    q = SimpleNamespace(query_id="q1", reference_ids=("r1",), instruction="change color")
    gallery = {"r1": "r1.jpg", "c1": "c1.jpg", "c2": "c2.jpg"}
    cand_map = {"q1": ["c1", "c2"]}
    with patch("torch.cuda.set_device"), \
         patch("training.predict_cirr_public.load_stage2_reranker", return_value=FakeReranker()):
        _rerank_worker(0, 1, RerankerConfig(top_c=2), [q], gallery, cand_map, str(tmp_path))

    pl = torch.load(tmp_path / "s2_rank_0.pt", map_location="cpu", weights_only=True)
    assert "logits" in pl and "probs" in pl
    assert pl["logits"]["q1"] == [2.0, -2.0]
    expected_probs = torch.sigmoid(torch.tensor([2.0, -2.0]))
    assert torch.allclose(torch.tensor(pl["probs"]["q1"]), expected_probs, atol=1e-6)


# ---------------------------------------------------------------------------
# 7. Weight sharing (embed_tokens + lm_head + visual) & Mutual k-NN voting
# ---------------------------------------------------------------------------


def _make_fake_qwen3_pair(mismatch_visual: bool = False, mismatch_embed: bool = False):
    torch.manual_seed(0)
    shared_embed_w = torch.randn(16, 8)
    shared_vis_w = torch.randn(8, 8)

    class FakeVisual(nn.Module):
        def __init__(self, w):
            super().__init__()
            self.proj = nn.Linear(8, 8, bias=False)
            with torch.no_grad():
                self.proj.weight.copy_(w)

    class FakeRetrieverModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.visual = FakeVisual(shared_vis_w)
            self.embed_tokens = nn.Embedding(16, 8)
            with torch.no_grad():
                self.embed_tokens.weight.copy_(shared_embed_w)
            self.text_layer = nn.Linear(8, 8, bias=False)

        def get_input_embeddings(self):
            return self.embed_tokens

    class FakeRerankerInner(nn.Module):
        def __init__(self):
            super().__init__()
            w = shared_vis_w + (0.5 if mismatch_visual else 0.0)
            self.visual = FakeVisual(w)
            self.embed_tokens = nn.Embedding(16, 8)
            with torch.no_grad():
                self.embed_tokens.weight.copy_(shared_embed_w + (0.5 if mismatch_embed else 0.0))
            self.text_layer = nn.Linear(8, 8, bias=False)

    class FakeRerankerModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = FakeRerankerInner()
            self.lm_head = nn.Linear(8, 16, bias=False)
            self.lm_head.weight = self.model.embed_tokens.weight

        def get_input_embeddings(self):
            return self.model.embed_tokens

        def set_input_embeddings(self, mod):
            self.model.embed_tokens = mod

        def get_output_embeddings(self):
            return self.lm_head

    return SimpleNamespace(model=FakeRetrieverModel()), SimpleNamespace(model=FakeRerankerModel())


def test_share_qwen3_backbone_weights_shares_embed_lm_head_and_visual():
    from ml.pipeline import count_unique_parameters, share_qwen3_backbone_weights

    ret, rer = _make_fake_qwen3_pair()
    # Before sharing: each has embed(128) + visual(64) + text(64) = 256 -> total 512
    assert count_unique_parameters(ret.model, rer.model) == 512

    stats = share_qwen3_backbone_weights(ret, rer, verify=True)
    assert stats["before_params"] == 512
    assert stats["after_params"] == 320  # 512 - 128(embed/lm_head) - 64(visual)
    assert stats["saved_params"] == 192
    assert stats["shared_embed"] and stats["shared_lm_head"] and stats["shared_visual"]

    # Confirm embed_tokens, lm_head, and visual all point to exact same storage
    assert rer.model.get_input_embeddings().weight.data_ptr() == ret.model.get_input_embeddings().weight.data_ptr()
    assert rer.model.get_output_embeddings().weight.data_ptr() == ret.model.get_input_embeddings().weight.data_ptr()
    assert rer.model.model.visual.proj.weight.data_ptr() == ret.model.visual.proj.weight.data_ptr()
    assert count_unique_parameters(ret.model, rer.model) == 320

    # Verification rejects mismatched weights instead of silently corrupting
    ret_bad_v, rer_bad_v = _make_fake_qwen3_pair(mismatch_visual=True)
    with pytest.raises(ValueError, match="Vision encoder weight mismatch"):
        share_qwen3_backbone_weights(ret_bad_v, rer_bad_v, verify=True)

    ret_bad_e, rer_bad_e = _make_fake_qwen3_pair(mismatch_embed=True)
    with pytest.raises(ValueError, match="embed_tokens weights differ"):
        share_qwen3_backbone_weights(ret_bad_e, rer_bad_e, verify=True)


def test_build_second_search_queries_and_mutual_knn_vote_query():
    from ml.pipeline import build_second_search_queries, mutual_knn_vote_query

    # Gallery: 2 clusters + 1 reference + 1 noisy hub
    g_ids = ["ref", "pos1", "pos2", "pos3", "neg1", "neg2"]
    g_emb = torch.nn.functional.normalize(
        torch.tensor([
            [1.0, 0.0, 0.0, 0.0],   # ref
            [0.95, 0.30, 0.0, 0.0], # pos1 (high S2)
            [0.92, 0.38, 0.0, 0.0], # pos2 (missing S2, close to pos1 & pos3)
            [0.94, 0.34, 0.0, 0.0], # pos3 (high S2)
            [0.0, 0.0, 1.0, 0.0],   # neg1 (low S2)
            [0.0, 0.0, 0.9, 0.4],   # neg2 (low S2)
        ], dtype=torch.float32),
        dim=-1,
    )
    g_id2idx = {gid: i for i, gid in enumerate(g_ids)}
    q_emb = torch.nn.functional.normalize(torch.tensor([[0.6, 0.2, 0.7, 0.0]], dtype=torch.float32), dim=-1)
    s1_preds = {"q0": ["pos1", "neg1", "pos3", "neg2"]}
    s2_logits = {"q0": {"pos1": 4.0, "pos3": 3.5, "neg1": -3.0, "neg2": -2.5}}

    q_new = build_second_search_queries(q_emb, ["q0"], s1_preds, s2_logits, g_emb, g_id2idx, top_c=4, top_m=2)
    assert q_new.shape == (1, 4)
    # Second search query should move closer to pos2 than original q_emb
    assert float(q_new[0] @ g_emb[2]) > float(q_emb[0] @ g_emb[2])

    # Mutual k-NN voting should interpolate pos2 from pos1/pos3 and rank all 3 positives above negatives
    cids = ["pos1", "pos2", "pos3", "neg1", "neg2"]
    cand_emb = g_emb[1:]
    s1_scores = (q_emb[0] @ cand_emb.T).tolist()
    ranked = mutual_knn_vote_query(
        cids, cand_emb, s1_scores, s2_logits["q0"], ref_emb=g_emb[0],
        k_neighbors=2, vote_weight=0.8, ref_weight=0.2, top_k=5,
    )
    assert set(ranked[:3]) == {"pos1", "pos2", "pos3"}
    assert set(ranked[3:]) == {"neg1", "neg2"}

    # Edge case: 0 or 1 candidates
    assert mutual_knn_vote_query([], cand_emb[:0], [], {}) == []
    assert mutual_knn_vote_query(["only"], cand_emb[:1], [0.5], {}) == ["only"]


def test_pinpoint_postprocess_mutual_knn_and_s2_cache_loader(tmp_path):
    from training.rerank_pinpoint_private_s2 import _load_s2_logits_cache, postprocess_pinpoint_mutual_knn

    # Cache loader merges both list-aligned (s1_preds + logits) and dict-per-query formats
    p_list = tmp_path / "list_shard.pt"
    p_dict = tmp_path / "dict_shard.pt"
    torch.save({"s1_preds": {"q0": ["a", "b"]}, "logits": {"q0": [2.0, -1e9]}}, p_list)
    torch.save({"logits": {"q0": {"c": 3.0, "b": -1.0}}}, p_dict)
    merged = _load_s2_logits_cache([str(p_list), str(p_dict)])
    assert merged == {"q0": {"a": 2.0, "c": 3.0, "b": -1.0}}

    # End-to-end postprocess_pinpoint_mutual_knn excludes references and failed gallery items
    g_ids = ["ref", "fail", "p1", "p2", "n1", "n2"]
    g_emb = torch.nn.functional.normalize(
        torch.tensor([
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.95, 0.3, 0.0],
            [0.93, 0.35, 0.0],
            [0.0, 0.0, 1.0],
            [0.1, 0.0, 0.99],
        ], dtype=torch.float32),
        dim=-1,
    )
    q_emb = torch.tensor([[0.9, 0.3, 0.1]], dtype=torch.float32)
    queries = [Query(query_id="q0", reference_ids=("ref",), instruction="test")]
    preds = postprocess_pinpoint_mutual_knn(
        queries, q_emb, g_ids, g_emb, failed_g={"fail"},
        s1_preds={"q0": ["p1", "n1", "p2", "n2"]},
        s2_logits_map={"q0": {"p1": 4.0, "n1": -3.0}},
        top_c=4, pool_k=6, k_neighbors=2, device="cpu",
    )
    assert "ref" not in preds["q0"] and "fail" not in preds["q0"]
    assert set(preds["q0"][:2]) == {"p1", "p2"}


def test_parameter_free_confidence_gated_rocchio_and_auto_sqrt_mknn():
    from ml.pipeline import build_second_search_queries, mutual_knn_vote_query

    g_emb = torch.nn.functional.normalize(
        torch.tensor([[1.0, 0.0], [0.98, 0.2], [0.0, 1.0], [0.1, 0.99]], dtype=torch.float32), dim=-1
    )
    g_id2idx = {"c0": 0, "c1": 1, "c2": 2, "c3": 3}
    q_emb = torch.nn.functional.normalize(torch.tensor([[0.6, 0.8], [0.6, 0.8]], dtype=torch.float32), dim=-1)

    # q_low has all negative logits (sigmoid < 0.5) -> must stay unchanged; q_hi has c0 > 0 -> shifts toward c0
    q_new = build_second_search_queries(
        q_emb,
        ["q_low", "q_hi"],
        {"q_low": ["c0", "c1"], "q_hi": ["c0", "c2"]},
        {"q_low": {"c0": -0.5, "c1": -2.0}, "q_hi": {"c0": 3.0, "c2": -2.0}},
        g_emb,
        g_id2idx,
        top_m=5,
        seed_weight=0.5,
        min_prob=0.5,
    )
    assert torch.allclose(q_new[0], q_emb[0], atol=1e-6)
    assert float(q_new[1] @ g_emb[0]) > float(q_emb[1] @ g_emb[0])

    # k_neighbors=0 triggers nonparametric k = floor(sqrt(m)) and symmetric vote_weight=1.0
    ranked = mutual_knn_vote_query(
        ["c0", "c1", "c2", "c3"],
        g_emb,
        [0.5, 0.4, 0.6, 0.3],
        {"c0": 3.0, "c2": -2.0},
        k_neighbors=0,
        temp_graph=0.12,
        missing_penalty=0.0,
        vote_weight=1.0,
        top_k=4,
    )
    assert set(ranked[:2]) == {"c0", "c1"}


def test_slerp_and_dual_negation_postprocess():
    from ml.pipeline import build_second_search_queries, slerp_embeddings
    from training.rerank_pinpoint_private_s2 import postprocess_pinpoint_mutual_knn

    v = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32)
    w = torch.tensor([[0.0, 1.0, 0.0]], dtype=torch.float32)
    assert torch.allclose(slerp_embeddings(v, w, 0.0), v, atol=1e-5)
    assert torch.allclose(slerp_embeddings(v, w, 1.0), w, atol=1e-5)
    mid = slerp_embeddings(v, w, 0.5)
    assert torch.allclose(mid, torch.tensor([[2**-0.5, 2**-0.5, 0.0]]), atol=1e-5)
    # Small-angle stability (identical vectors -> no NaN)
    same = slerp_embeddings(v, v, 0.85)
    assert torch.isfinite(same).all() and torch.allclose(same, v, atol=1e-5)

    # Spherical Second Search + Dual-Negation subtraction penalizes negated gallery cluster
    g_ids = ["ref", "pos", "neg_bad", "other"]
    g_emb = torch.nn.functional.normalize(
        torch.tensor([
            [1.0, 0.0, 0.0],
            [0.7, 0.7, 0.0],
            [0.0, 0.0, 1.0],
            [0.2, 0.2, 0.9],
        ], dtype=torch.float32),
        dim=-1,
    )
    q_emb = torch.nn.functional.normalize(torch.tensor([[0.5, 0.5, 0.7]], dtype=torch.float32), dim=-1)
    q_prf = build_second_search_queries(
        q_emb, ["q0"], {"q0": ["pos", "neg_bad"]}, {"q0": {"pos": 3.0, "neg_bad": -2.0}},
        g_emb, {g: i for i, g in enumerate(g_ids)}, top_m=5, min_prob=0.5, slerp_t=0.25,
    )
    assert float(q_prf[0] @ g_emb[1]) > float(q_emb[0] @ g_emb[1])

    queries = [Query(query_id="q0", reference_ids=("ref",), instruction="no blue")]
    preds = postprocess_pinpoint_mutual_knn(
        queries, q_emb, g_ids, g_emb, failed_g=set(),
        s1_preds={"q0": ["pos", "neg_bad", "other"]},
        s2_logits_map={"q0": {"pos": 3.0, "neg_bad": -2.0}},
        top_c=3, pool_k=4, k_neighbors=2, ref_weight=0.0, vote_weight=1.0,
        slerp_alpha=0.85, slerp_prf_t=0.25,
        neg_embs={0: torch.tensor([0.0, 0.0, 1.0])}, neg_weight=0.15, device="cpu",
    )
    assert "ref" not in preds["q0"]
    assert preds["q0"][0] == "pos"

    from training.encode_pinpoint_multiprompt import extract_neg_phrase
    assert extract_neg_phrase("red dress without sleeves, no logos") == "sleeves, logos"
    assert extract_neg_phrase("make it brighter") == ""

    # Live Stage 2 candidate selection (_compute_s1_top_k) respects SLERP + Dual-Negation
    from training.rerank_pinpoint_private_s2 import _compute_s1_top_k
    p_raw, _ = _compute_s1_top_k(queries, q_emb, g_ids, g_emb, failed_g=set(), k=3, device="cpu")
    p_upg, _ = _compute_s1_top_k(
        queries, q_emb, g_ids, g_emb, failed_g=set(), k=3, device="cpu",
        slerp_alpha=0.85, neg_embs={0: torch.tensor([0.0, 0.0, 1.0])}, neg_weight=0.5,
    )
    assert p_raw["q0"][0] == "other"
    assert p_upg["q0"][0] == "pos" and "ref" not in p_upg["q0"]
