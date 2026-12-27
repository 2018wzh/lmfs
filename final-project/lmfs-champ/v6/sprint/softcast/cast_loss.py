"""Nine-choice loss for the logits_to_keep interface in train/train_lora.py."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def selected_cast_loss(logits, labels, positions, candidates, teacher_probs=None, *, alpha=0.0):
    """Return one loss per row. Teacher columns follow the current menu A..I at T=1.

    logits has shape [batch, len(positions), vocab]. labels is the full causal
    sequence, with a single supervised answer token per row and no EOS target.
    Use alpha=0 for the hard control. The caller applies task weighting and reduction.
    """
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be in [0, 1]")
    if candidates is None or tuple(candidates) != tuple(range(32, 41)):
        raise ValueError("expected the Qwen3.5 [CAST] token IDs for A through I in order")
    if (logits.ndim != 3 or labels.ndim != 2 or positions.ndim != 1
            or logits.shape[:2] != (labels.shape[0], positions.numel())
            or logits.size(-1) < 41 or not positions.numel()
            or labels.device != logits.device or positions.device != logits.device):
        raise ValueError("pass logits sliced by logits_to_keep and full labels on the same device")
    if positions.dtype != torch.long or labels.dtype != torch.long:
        raise ValueError("expected int64 positions and labels")
    if not ((positions >= 0) & (positions + 1 < labels.shape[1])).all():
        raise ValueError("causal prediction position out of bounds")
    targets = labels.index_select(1, positions + 1)
    valid = targets != -100
    if not ((labels != -100).sum(1).eq(1) & valid.sum(1).eq(1)).all():
        raise ValueError("expected exactly one supervised [CAST] choice per row")
    gold = targets[valid] - 32
    if not ((gold >= 0) & (gold < 9)).all():
        raise ValueError("gold token is outside A through I")
    scores = logits[..., 32:41][valid].float()
    hard = F.cross_entropy(scores, gold, reduction="none")
    if alpha == 0:
        return hard
    if teacher_probs is None:
        raise ValueError("missing teacher probabilities")
    q = torch.as_tensor(teacher_probs, device=scores.device, dtype=torch.float32).detach()
    if (q.shape != scores.shape or not torch.isfinite(q).all() or (q < 0).any()
            or not torch.allclose(q.sum(-1), torch.ones_like(hard), atol=1e-5, rtol=0)):
        raise ValueError("expected a normalized finite [batch, 9] teacher matrix")
    gold_prob = q.gather(1, gold[:, None])
    if not ((q >= gold_prob).sum(1) == 1).all():
        raise ValueError("teacher must strictly prefer the admitted training label")
    kl = F.kl_div(F.log_softmax(scores, dim=-1), q, reduction="none").sum(-1)
    return (1 - alpha) * hard + alpha * kl
