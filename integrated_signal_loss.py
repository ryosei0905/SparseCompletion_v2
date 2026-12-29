"""Extra signal loss for the integrated candidate, applied only to self data."""

import torch
import torch.nn.functional as F


def hard_negative_light_loss(logits, labels, *, fraction=0.25, weight=0.5):
    """Add cross entropy on the No-Light/Red examples most prone to false Green."""
    if not (0 < fraction <= 1 and weight >= 0):
        raise ValueError("Invalid hard-negative settings")
    if weight == 0:
        return logits.new_zeros(())
    green = logits.detach().softmax(dim=1)[:, 1]
    terms = []
    for label in (0, 2):  # No-Light and Red in the existing class order
        indices = torch.where(labels == label)[0]
        if indices.numel():
            count = max(1, (indices.numel() * fraction).__ceil__())
            hardest = indices[green[indices].topk(count).indices]
            terms.append(F.cross_entropy(logits[hardest], labels[hardest]))
    return weight * torch.stack(terms).mean() if terms else logits.sum() * 0
