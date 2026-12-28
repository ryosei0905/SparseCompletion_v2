"""Optional train-only objectives for controlled signal experiments."""
import math
import torch
import torch.nn.functional as F


class ScoreMemory:
    """Detached train-only scores for batches without Green examples."""
    def __init__(self, limit=256):
        self.limit = limit
        self.scores = []
        self.labels = []

    def update(self, logits, labels):
        scores = (logits[:, 1] - torch.logsumexp(logits[:, [0, 2]], dim=1)).detach()
        self.scores.append(scores)
        self.labels.append(labels.detach())
        while sum(x.numel() for x in self.scores) > self.limit:
            self.scores.pop(0)
            self.labels.pop(0)

    def tensors(self):
        return torch.cat(self.scores), torch.cat(self.labels)


def partial_auc_loss(logits, labels, memory, fraction=0.1, temperature=1.0):
    """Pair Green with the highest-scoring Red and No-Light negatives.

    This is a smooth pairwise low-FPR partial-AUC surrogate, rather than the
    full pAUC optimization algorithm from the cited paper.
    """
    scores = logits[:, 1] - torch.logsumexp(logits[:, [0, 2]], dim=1)
    old_scores, old_labels = memory.tensors() if memory.scores else (
        scores.new_empty(0), labels.new_empty(0))
    positive = scores[labels == 1]
    negative_terms = []
    for cls in (0, 2):
        current = scores[labels == cls]
        archived = old_scores[old_labels == cls]
        candidates = torch.cat((current, archived))
        if candidates.numel() == 0:
            continue
        top = candidates.topk(max(1, math.ceil(candidates.numel() * fraction))).values
        pos = torch.cat((positive, old_scores[old_labels == 1]))
        if pos.numel():
            negative_terms.append(F.softplus((top[:, None] - pos[None, :]) / temperature).mean())
    memory.update(logits, labels)
    return torch.stack(negative_terms).mean() if negative_terms else logits.sum() * 0


class FeatureMemory:
    def __init__(self, limit=256):
        self.limit, self.features, self.labels = limit, [], []

    def update(self, features, labels):
        self.features.append(F.normalize(features.detach(), dim=1))
        self.labels.append(labels.detach())
        while sum(x.shape[0] for x in self.features) > self.limit:
            self.features.pop(0)
            self.labels.pop(0)


def supervised_contrastive_loss(features, labels, memory, temperature=0.1):
    current = F.normalize(features, dim=1)
    bank = torch.cat((current, *memory.features))
    targets = torch.cat((labels, *memory.labels))
    similarity = current @ bank.T / temperature
    positive = labels[:, None] == targets[None, :]
    self_mask = torch.zeros_like(positive)
    self_mask[:, :len(labels)].fill_diagonal_(True)
    positive &= ~self_mask
    similarity = similarity.masked_fill(self_mask, -1e4)
    logp = similarity - torch.logsumexp(similarity, dim=1, keepdim=True)
    per_sample = -(logp * positive).sum(dim=1) / positive.sum(dim=1).clamp(min=1)
    valid = positive.any(dim=1)
    terms = [per_sample[(labels == cls) & valid].mean()
             for cls in (0, 1, 2) if ((labels == cls) & valid).any()]
    memory.update(features, labels)
    return torch.stack(terms).mean() if terms else features.sum() * 0


class TaskBalance(torch.nn.Module):
    """Persistent train-only state for GradNorm or FAMO task weighting."""
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.register_buffer("weights", torch.ones(3))
        self.register_buffer("initial", torch.zeros(3))
        self.register_buffer("logits", torch.zeros(3))
        self.register_buffer("adam_m", torch.zeros(3))
        self.register_buffer("adam_v", torch.zeros(3))
        self.register_buffer("step", torch.zeros((), dtype=torch.long))

    def weighted(self, losses):
        if self.mode == "gradnorm":
            return (self.weights.detach() * losses).sum()
        z = self.logits.detach().softmax(dim=0)
        d = losses.clamp(min=1e-8)
        normalizer = (z / d).sum().detach()
        return (d.log() * z / normalizer).sum()

    @torch.no_grad()
    def gradnorm_update(self, norms, losses, alpha=1.5, rate=0.025):
        if self.step.item() == 0:
            self.initial.copy_(losses.detach().clamp(min=1e-8))
        relative = losses.detach() / self.initial.clamp(min=1e-8)
        relative = relative / relative.mean()
        actual = self.weights * norms.detach()
        target = actual.mean() * relative.pow(alpha)
        self.weights -= rate * (actual - target).sign() * norms.detach()
        self.weights.clamp_(min=0.02)
        self.weights.mul_(3 / self.weights.sum())
        self.step += 1

    @torch.no_grad()
    def famo_update(self, before, after, rate=0.025, decay=0.01):
        delta = before.detach().clamp(min=1e-8).log() - after.detach().clamp(min=1e-8).log()
        z = self.logits.softmax(dim=0)
        gradient = z * (delta - (z * delta).sum()) + decay * self.logits
        self.step += 1
        self.adam_m.mul_(0.9).add_(gradient, alpha=0.1)
        self.adam_v.mul_(0.999).addcmul_(gradient, gradient, value=0.001)
        t = self.step.item()
        self.logits -= rate * (self.adam_m / (1 - 0.9 ** t)) / (
            (self.adam_v / (1 - 0.999 ** t)).sqrt() + 1e-8)
