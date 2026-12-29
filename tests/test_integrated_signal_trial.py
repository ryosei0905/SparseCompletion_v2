import torch

from integrated_signal_loss import hard_negative_light_loss
from integrated_signal_trial import HARD_NEGATIVE, MODEL


def test_candidate_configuration():
    assert MODEL.decoder == "lightweight"
    assert MODEL.signal == "imvisible-v2"
    assert HARD_NEGATIVE == {"hard_negative_fraction": 0.25, "hard_negative_weight": 0.5}


def test_hard_negative_loss_only_targets_red_and_no_light():
    # Class order: No-Light, Green, Red. These negatives favour Green.
    logits = torch.tensor([[0.1, 4.0, 0.0], [0.0, 4.0, 0.1], [0.0, 5.0, 0.0]],
                          requires_grad=True)
    labels = torch.tensor([0, 2, 1])
    loss = hard_negative_light_loss(logits, labels, fraction=1.0, weight=0.5)
    assert torch.isfinite(loss) and loss.item() > 0
    loss.backward()
    assert logits.grad[0, 1] > 0 and logits.grad[1, 1] > 0
    assert logits.grad[2].abs().sum() == 0
