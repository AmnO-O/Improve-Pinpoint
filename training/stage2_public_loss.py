"""Public-training helpers for composed-image pair reranking (Stage 2).

Ported from CIRR_ZeroShot_4B_Kit/stage2_loss.py:
- `public_list_loss`: class-balanced BCE + 0.5 * Listwise CE + 0.25 * All-pairs Hinge
  + optional gated external-teacher KL, with `unknown = -1` mask support.
- `build_public_slate`: K-slot slate builder strictly excluding `ref_ids` and drawing
  round-robin across `group`, `hard1_10` (S1 Top 1-10), `mid11_50` (S1 Top 11-50),
  `tail51+`, and `other`.
- `grad_cache_public_step`: two-pass GradCache with CPU + CUDA RNG replay via `fork_rng`.
- `align_teacher_logits`: ID-joined offline teacher score alignment.
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from math import isfinite
import random

import torch
import torch.nn.functional as F

_PUBLIC_TRAIN = frozenset({"cirr", "fashioniq", "coco", "synthetic_public"})


@dataclass(frozen=True)
class Slate:
    ids: tuple[str | None, ...]
    labels: tuple[int, ...]
    origins: tuple[str, ...]


def _ids(xs: Iterable[str]) -> list[str]:
    if isinstance(xs, (str, bytes)):
        raise TypeError("expected a collection of image IDs")
    out = list(xs)
    if any(not isinstance(x, str) or not x.strip() for x in out):
        raise ValueError("IDs must be nonempty strings")
    return list(dict.fromkeys(out))


def build_public_slate(
    *,
    dataset: str,
    split: str,
    positive_ids: Iterable[str],
    negative_ids: Iterable[str],
    ref_ids: Iterable[str],
    group_order: Sequence[str],
    s1_order: Sequence[str],
    uncertain_ids: Iterable[str] = (),
    k: int = 10,
    seed: int = 0,
) -> Slate:
    """Build one K-slot slate, shuffled deterministically per query/epoch.

    `negative_ids` is an explicit query-local allowlist of negatives.
    Uses group / S1 1-10 / S1 11-50 / S1 51+ / other buckets round-robin,
    strictly excluding all `ref_ids`, `positive_ids`, and `uncertain_ids`,
    and pads with `(None, -1, 'pad')` if fewer than `k` items are available.
    """
    if dataset not in _PUBLIC_TRAIN or split != "train":
        raise ValueError("public training source and split='train' required")
    if type(k) is not int or k < 2 or k > 64:
        raise ValueError("k must be an integer from 2 to 64; proposed K is 10 or 12")
    p, n, ref, unknown = (set(_ids(x)) for x in (positive_ids, negative_ids, ref_ids, uncertain_ids))
    if not 1 <= len(ref) <= 2 or not p or p & ref or p & (n | unknown):
        raise ValueError("missing or contradictory references/positive/negative labels")
    # Uncertain status always wins over a negative label; never use any ref as a negative.
    n -= unknown | ref
    if not n:
        raise ValueError("no certified negative; skip and record this public row")
    rng = random.Random(seed)
    pos = sorted(p)
    rng.shuffle(pos)
    chosen = [(x, 1, "positive") for x in pos[: k - 1]]
    ranked = _ids(s1_order)
    group = _ids(group_order)
    buckets: list[tuple[str, list[str]]] = []
    used = set()
    for name, order in (
        ("group", group),
        ("hard1_10", ranked[:10]),
        ("mid11_50", ranked[10:50]),
        ("tail51+", ranked[50:]),
        ("other", sorted(n)),
    ):
        fresh = [x for x in order if x in n and x not in used]
        used.update(fresh)
        rng.shuffle(fresh)
        buckets.append((name, fresh))
    while len(chosen) < k:
        before = len(chosen)
        for name, pool in buckets:
            if pool:
                chosen.append((pool.pop(), 0, name))
                if len(chosen) == k:
                    break
        if before == len(chosen):
            break
    rng.shuffle(chosen)
    ids = tuple(x[0] for x in chosen) + (None,) * (k - len(chosen))
    labels = tuple(x[1] for x in chosen) + (-1,) * (k - len(chosen))
    origins = tuple(x[2] for x in chosen) + ("pad",) * (k - len(chosen))
    return Slate(ids, labels, origins)


@dataclass(frozen=True)
class LossConfig:
    bce: float = 1.0
    listwise: float = 0.5
    pairwise: float = 0.25
    distill: float = 0.0  # opt-in only with public offline teacher scores
    margin: float = 1.0
    temperature: float = 2.0
    teacher_gate_margin: float = 0.5

    def __post_init__(self):
        weights = (self.bce, self.listwise, self.pairwise, self.distill)
        if any(not isfinite(w) or w < 0 for w in (*weights, self.margin, self.teacher_gate_margin)):
            raise ValueError("weights and margins must be finite and nonnegative")
        if sum(weights[:3]) <= 0:
            raise ValueError("at least one supervised component is required")
        if not isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("temperature must be positive and finite")


def public_list_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    teacher_logits: torch.Tensor | None = None,
    cfg: LossConfig = LossConfig(),
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Query-balanced loss; returns differentiable scalar + detached scalar metrics.

    Labels: +1=positive, 0=negative, -1=unknown/padding (completely masked out).
    Normalizes positive/negative BCE separately. Listwise CE gives every known
    positive uniform mass; all-pairs hinge compares all pos/neg pairs (never pos/pos).
    Optional teacher KL is gated by `min(t_pos) - max(t_neg) >= teacher_gate_margin`.
    """
    if not logits.is_floating_point() or logits.ndim != 2 or min(logits.shape) < 1:
        raise ValueError("logits must be nonempty floating [batch,slate]")
    if labels.shape != logits.shape or labels.device != logits.device:
        raise ValueError("labels must match [batch,slate] and device")
    if labels.is_complex() or not ((labels == -1) | (labels == 0) | (labels == 1)).all().item():
        raise ValueError("labels must be -1, 0, or 1")
    pos, neg = labels == 1, labels == 0
    valid = pos | neg
    np_, nn = pos.sum(1), neg.sum(1)
    if ((np_ == 0) | (nn == 0)).any().item():
        raise ValueError("each slate needs a positive and a certified negative")
    if cfg.distill and teacher_logits is None:
        raise ValueError("nonzero distill weight needs aligned teacher logits")

    def clean(x):
        if not x.is_floating_point() or x.shape != logits.shape or x.device != logits.device:
            raise ValueError("incompatible tensor shape, dtype or device")
        x = x.float().masked_fill(~valid, 0.0)
        if not torch.isfinite(x).all().item():
            raise ValueError("non-finite supervised logits")
        return x

    s = clean(logits)
    b = 0.5 * ((F.softplus(-s) * pos).sum(1) / np_ + (F.softplus(s) * neg).sum(1) / nn)
    logp = F.log_softmax(s.masked_fill(~valid, -torch.inf), dim=1).masked_fill(~valid, 0.0)
    li = -(logp * pos).sum(1) / np_
    pairs = pos[:, :, None] & neg[:, None, :]
    hi = F.relu(cfg.margin - s[:, :, None] + s[:, None, :]).masked_fill(~pairs, 0.0).sum((1, 2)) / (np_ * nn)
    kd, gate = torch.zeros_like(b), torch.zeros_like(b, dtype=torch.bool)
    if teacher_logits is not None:
        t = clean(teacher_logits.detach())
        gap = t.masked_fill(~pos, torch.inf).amin(1) - t.masked_fill(~neg, -torch.inf).amax(1)
        gate = gap >= cfg.teacher_gate_margin
        T = cfg.temperature
        logq = F.log_softmax((t / T).masked_fill(~valid, -torch.inf), 1).masked_fill(~valid, 0.0)
        logs = F.log_softmax((s / T).masked_fill(~valid, -torch.inf), 1).masked_fill(~valid, 0.0)
        q = logq.exp().masked_fill(~valid, 0.0)
        kd = (T * T * (q * (logq - logs)).sum(1)).masked_fill(~gate, 0.0)
    total = (cfg.bce * b + cfg.listwise * li + cfg.pairwise * hi + cfg.distill * kd).mean()
    if not torch.isfinite(total).item():
        raise ValueError("non-finite loss")
    parts = {
        n: v.detach().mean()
        for n, v in (("bce", b), ("listwise", li), ("pairwise", hi), ("distill", kd), ("gate_fraction", gate.float()))
    }
    return total, parts


def grad_cache_public_step(
    score_chunk_fn,
    items,
    labels,
    *,
    micro_batch: int = 1,
    device="cpu",
    cfg: LossConfig = LossConfig(),
    teacher=None,
    grad_scale: float = 1.0,
    scaler=None,
    no_sync_ctx=None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Two-pass GradCache for `public_list_loss` with CPU + CUDA RNG replay via `fork_rng`."""
    device = torch.device(device)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("only CPU or one explicit CUDA device is supported")
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    if (
        not items
        or type(micro_batch) is not int
        or micro_batch < 1
        or not isfinite(grad_scale)
        or grad_scale <= 0
    ):
        raise ValueError("nonempty items, positive micro_batch and grad_scale required")
    y = torch.as_tensor(labels, device=device)
    if y.shape != (len(items),):
        raise ValueError("labels must be one value per actual candidate")
    t = None if teacher is None else torch.as_tensor(teacher, device=device).detach()
    if t is not None and t.shape != y.shape:
        raise ValueError("aligned teacher per candidate required")
    devs = [] if device.type == "cpu" else [device.index]

    def scored(chunk):
        a = score_chunk_fn(chunk)
        if a.device != device or a.shape != (len(chunk),) or not a.is_floating_point():
            raise ValueError("callback must return raw floating [len(chunk)] on given device")
        return a.float()

    states, chunks, cached = [], [], []
    with torch.no_grad():
        for start in range(0, len(items), micro_batch):
            chunk = items[start : start + micro_batch]
            states.append((torch.get_rng_state(), torch.cuda.get_rng_state(device) if devs else None))
            chunks.append(chunk)
            cached.append(scored(chunk).detach())
    leaf = torch.cat(cached).detach().requires_grad_(True)
    loss, stats = public_list_loss(
        leaf[None, :],
        y[None, :],
        cfg=cfg,
        teacher_logits=None if t is None else t[None, :],
    )
    (g,) = torch.autograd.grad(loss, leaf)
    g = g.detach() * grad_scale
    if scaler is not None:
        g = scaler.scale(g)
    offset = 0
    for i, (chunk, (cpu_state, cuda_state)) in enumerate(zip(chunks, states)):
        with torch.random.fork_rng(devices=devs):
            torch.set_rng_state(cpu_state)
            if devs:
                torch.cuda.set_rng_state(cuda_state, device)
            with no_sync_ctx(i == len(chunks) - 1) if no_sync_ctx else nullcontext():
                scores = scored(chunk)
                scores.backward(g[offset : offset + len(chunk)])
        offset += len(chunk)
    return loss.detach(), stats


def align_teacher_logits(
    candidate_ids: Sequence[str],
    teacher_ids: Sequence[str],
    teacher_scores: Sequence[float],
) -> list[float]:
    """Join one public training teacher row by ID, never by rank/position."""
    ids, tids = _ids(candidate_ids), _ids(teacher_ids)
    if not ids or len(ids) != len(candidate_ids) or len(tids) != len(teacher_ids):
        raise ValueError("empty or duplicate IDs in teacher join")
    if len(tids) != len(teacher_scores) or not all(isfinite(x) for x in teacher_scores):
        raise ValueError("missing or non-finite teacher scores")
    by_id = dict(zip(tids, teacher_scores))
    if set(ids) - by_id.keys():
        raise ValueError("missing teacher ID; disable KD for this query or rescore the slate")
    return [float(by_id[x]) for x in ids]
