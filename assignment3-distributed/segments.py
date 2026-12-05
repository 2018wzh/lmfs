import torch


def continuous_segments(docs):
    """Turn integer document labels into IDs for consecutive runs along time."""
    if docs is None or docs.shape[-1] == 0:
        return docs
    changed = torch.empty_like(docs, dtype=torch.bool)
    changed[..., 0] = False
    torch.ne(docs[..., 1:], docs[..., :-1], out=changed[..., 1:])
    return changed.cumsum(dim=-1, dtype=torch.int32)
