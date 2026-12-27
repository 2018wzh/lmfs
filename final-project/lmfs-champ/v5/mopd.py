"""Training-only sampled-token scoring and clipped distillation objective."""
import torch
from torch.nn import functional as F


def action_logps(logits, token_ids, mask):
    """logits[B,T,V] predict tokens[B,T] at the following position."""
    if logits.shape[:-1] != token_ids.shape or mask.shape != token_ids.shape:
        raise ValueError('logit/token/mask shapes differ')
    if mask.dtype != torch.bool or mask[:, 0].any() or not mask.any():
        raise ValueError('invalid action positions')
    active = mask[:, 1:]
    return -F.cross_entropy(logits[:, :-1][active].float(), token_ids[:, 1:][active], reduction='none')


def loss(student, rollout, expert, *, gap_cap=2.0, ratio_cap=2.0):
    """Use one frozen expert for the corresponding subject, no sequence reward."""
    if not (student.shape == rollout.shape == expert.shape) or student.numel() == 0:
        raise ValueError('action counts differ or empty')
    if not gap_cap > 0 or not ratio_cap > 0:
        raise ValueError('nonpositive clipping bound')
    with torch.no_grad():
        if not torch.isfinite(torch.stack([student, rollout, expert])).all():
            raise ValueError('invalid log probabilities')
        adv = (expert - rollout).clamp(-gap_cap, gap_cap)
        w = (student - rollout).exp().clamp_max(ratio_cap)
    return -(w * adv * student).mean()


def classification_loss(student_logits, expert_logits, target, alpha=0.25):
    """Only for complete aligned 4B label distributions."""
    if student_logits.shape != expert_logits.shape or student_logits.size(-1) not in (4, 9):
        raise ValueError('expected all A-D or A-I labels')
    if not 0 <= alpha <= 1 or not torch.isfinite(expert_logits).all():
        raise ValueError('bad teacher')
    hard = F.cross_entropy(student_logits.float(), target)
    kl = F.kl_div(student_logits.float().log_softmax(-1),
                  expert_logits.detach().float().softmax(-1),reduction='batchmean')
    return hard * (1-alpha) + kl * alpha
