"""Project conflicting task gradients on the shared encoder."""
from math import isfinite
from random import Random

import torch


TASKS = ("depth", "crosswalk", "signal")


def flat_gradients(losses, parameters):
    rows = []
    for loss in losses:
        gradients = (torch.autograd.grad(loss, parameters, retain_graph=True, allow_unused=True)
                     if loss.requires_grad else (None,) * len(parameters))
        rows.append(torch.cat([
            (grad if grad is not None else torch.zeros_like(parameter)).reshape(-1)
            for parameter, grad in zip(parameters, gradients, strict=True)
        ]))
    return torch.stack(rows)


def projection_weights(gram, rng):
    """Compute the sum of projected gradients in the original gradient basis."""
    if not all(isfinite(value) for row in gram for value in row):
        raise FloatingPointError("Nonfinite PCGrad task gradient")
    count = len(gram)
    total = [0.0] * count
    for i in range(count):
        weights = [float(i == j) for j in range(count)]
        others = [j for j in range(count) if j != i and gram[j][j] > 0]
        rng.shuffle(others)
        for j in others:
            dot = sum(weight * gram[k][j] for k, weight in enumerate(weights))
            if dot < 0:
                weights[j] -= dot / gram[j][j]
        total = [a + b for a, b in zip(total, weights, strict=True)]
    return total


def backward(model, loss, task_losses, seed, epoch, step):
    parameters = tuple(parameter for parameter in model.encoder.parameters() if parameter.requires_grad)
    gradients = flat_gradients(task_losses, parameters)
    gram = (gradients @ gradients.T).tolist()
    # A separate, per-step RNG makes projection order independent of the training RNG and resume.
    weights = projection_weights(gram, Random(f"{seed}:{epoch}:{step}"))
    loss.backward()
    if all(weight == 1 for weight in weights):
        return
    projected = gradients.T.mv(gradients.new_tensor(weights))
    for parameter, gradient in zip(parameters, projected.split([p.numel() for p in parameters]), strict=True):
        if parameter.grad is not None:
            parameter.grad.copy_(gradient.view_as(parameter))
