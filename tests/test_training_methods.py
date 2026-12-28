"""Fast checks of the optional training objectives and model wiring."""
import unittest

import torch
import torch.nn.functional as F

from model import MultiTaskNet
from training_methods import (ScoreMemory, FeatureMemory, TaskBalance,
                              partial_auc_loss, supervised_contrastive_loss)


class TrainingMethodsTest(unittest.TestCase):
    def test_partial_auc_penalizes_false_green(self):
        logits = torch.tensor([[0., 3., 0.], [0., 3., 0.], [0., 3., 0.]],
                              requires_grad=True)
        labels = torch.tensor([0, 1, 2])
        loss = partial_auc_loss(logits, labels, ScoreMemory())
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertGreater(logits.grad[0, 1].item(), 0)
        self.assertGreater(logits.grad[2, 1].item(), 0)

    def test_contrastive_and_task_balancers_are_finite(self):
        features = torch.randn(6, 8, requires_grad=True)
        labels = torch.tensor([0, 0, 1, 1, 2, 2])
        loss = supervised_contrastive_loss(features, labels, FeatureMemory())
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertGreater(features.grad.abs().sum(), 0)
        for mode in ("gradnorm", "famo"):
            balancer = TaskBalance(mode)
            tasks = torch.tensor([1., 2., 3.], requires_grad=True)
            if mode == "gradnorm":
                balancer.gradnorm_update(torch.ones(3), tasks)
            else:
                balancer.famo_update(tasks, tasks * .9)
            objective = balancer.weighted(tasks)
            self.assertTrue(torch.isfinite(objective))
            objective.backward()
            self.assertTrue(torch.isfinite(tasks.grad).all())
            restored = TaskBalance(mode)
            restored.load_state_dict(balancer.state_dict())
            torch.testing.assert_close(restored.weighted(tasks), objective)

    def test_signal_projection_and_joint_external_batch(self):
        model = MultiTaskNet(pretrained=False, predict_bbox=False, predict_height=False,
                             signal_separate_projection=True, signal_embedding=True)
        output = model(torch.rand(2, 3, 64, 32))
        self.assertEqual(output["signal_embedding"].shape, (2, 256))
        self.assertEqual(output["light"].shape, (2, 3))
        F.cross_entropy(output["light"], torch.tensor([0, 1])).backward()
        self.assertIsNotNone(model.signal_projection[0].weight.grad)
        plain = MultiTaskNet(pretrained=False, predict_bbox=False, predict_height=False)
        mixed = plain(torch.rand(2, 3, 64, 32), external_images=torch.rand(2, 3, 64, 32))
        self.assertEqual(mixed["external_light"].shape, (2, 3))


if __name__ == "__main__":
    unittest.main()
