import unittest

import torch
from torch import nn

from pcgrad import backward


class PCGradTests(unittest.TestCase):
    def model(self):
        model = nn.Module()
        model.encoder = nn.Linear(2, 1, bias=False)
        model.private = nn.Parameter(torch.tensor(1.0))
        return model

    def test_only_shared_conflicting_gradients_are_projected(self):
        model = self.model()
        x, y = model.encoder.weight[0]
        losses = (3 * x + 2 * model.private, -x + y, model.private.new_zeros(()))
        rng_state = torch.get_rng_state()
        backward(model, sum(losses), losses, 42, 5, 0)
        torch.testing.assert_close(model.encoder.weight.grad, torch.tensor([[1.5, 2.5]]))
        torch.testing.assert_close(model.private.grad, torch.tensor(2.0))
        self.assertTrue(torch.equal(torch.get_rng_state(), rng_state))

    def test_compatible_gradients_match_ordinary_backward(self):
        model = self.model()
        x, y = model.encoder.weight[0]
        losses = (2 * x, x + y, model.private.square())
        loss = sum(losses)
        expected = torch.autograd.grad(loss, tuple(model.parameters()), retain_graph=True)
        backward(model, loss, losses, 43, 99, 3)
        for p, gradient in zip(model.parameters(), expected, strict=True):
            self.assertTrue(torch.equal(p.grad, gradient))
